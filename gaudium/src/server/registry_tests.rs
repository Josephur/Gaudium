//! The private model registry across restarts.
use super::embed_http_tests::{build_embed_harness, make_temp_model};
use super::*;
use crate::server::first_load::{by_person, read, After, Ask, First, Pick, Why};
use crate::server::load_origin::By;
use crate::server::registry::{forwarded, publish, restore_from};
use std::fs;

struct Dir(PathBuf);
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn setup(label: &str) -> (Dir, Dir, ServerConfig) {
    let model = Dir(make_temp_model(label, false, None));
    fs::write(model.0.join("model.safetensors"), b"").unwrap();
    let base = Dir(std::env::temp_dir().join(format!("gaudium-{label}-{}", std::process::id())));
    let _ = fs::remove_dir_all(&base.0);
    fs::create_dir_all(&base.0).unwrap();
    let root = model.0.parent().unwrap().to_str().unwrap();
    fs::write(base.0.join("roots"), root).unwrap();
    let e = build_embed_harness(&[("first", true, Some("last"))], 4096, 64, 1, Vec::new(), None);
    let cfg = e.h.state.cfg.clone();
    (base, model, cfg)
}

fn entry(id: &str, path: &std::path::Path) -> String {
    format!(r#"{{"id":"{id}","path":"{}","draft":"","context":2048}}"#, path.display())
}

fn ids(cfg: &ServerConfig) -> Vec<&str> {
    cfg.models.iter().map(|m| m.id.as_str()).collect()
}

#[test]
fn an_accepted_entry_that_no_longer_loads_never_stops_the_server() {
    let (base, model, cfg) = setup("registry-stale");
    let gone = entry("gone", &model.0.join("deleted"));
    let taken = entry("FIRST", &model.0);
    let good = entry("good", &model.0);
    let too_long = good.replace("good", "long").replace("2048", "8192");
    let head = r#"{"head":"h.dfusion","id":"gone"}"#;
    let active = format!("{gone}\n{taken}\nnot json\n{too_long}\n{head}\n{good}\n");
    publish(&base.0, "active", &active).unwrap();
    let mut c = cfg.clone();
    assert_eq!(restore_from(&mut c, &base.0), Ok(false));
    assert_eq!(ids(&c), ["first", "good"]);
    assert_eq!(c.per_model.len(), cfg.per_model.len() + 1);

    // a new entry still registers beside the stale ones
    let new = entry("new", &model.0);
    publish(&base.0, "pending", &format!("{active}{new}\n")).unwrap();
    let mut c = cfg.clone();
    assert_eq!(restore_from(&mut c, &base.0), Ok(true));
    assert_eq!(ids(&c), ["first", "good", "new"]);
}

#[test]
fn a_refused_trial_is_tried_once_and_the_accepted_entries_return() {
    let (base, model, cfg) = setup("registry-trial");
    let good = entry("good", &model.0);
    publish(&base.0, "active", &format!("{good}\n")).unwrap();
    let bad = entry("bad", &model.0.join("missing"));
    publish(&base.0, "pending", &format!("{good}\n{bad}\n")).unwrap();
    assert!(restore_from(&mut cfg.clone(), &base.0).is_err());
    let mut c = cfg.clone();
    assert_eq!(restore_from(&mut c, &base.0), Ok(false));
    assert_eq!(ids(&c), ["first", "good"]);
}

#[cfg(unix)]
#[test]
fn registry_files_are_private_and_replaced_whole() {
    use std::os::unix::fs::PermissionsExt;
    let (base, _model, _) = setup("registry-files");
    fs::write(base.0.join("editing"), "a longer line left by an interrupted edit").unwrap();
    publish(&base.0, "pending", "x\n").unwrap();
    let file = base.0.join("pending");
    assert_eq!(fs::read_to_string(&file).unwrap(), "x\n");
    assert_eq!(fs::metadata(&file).unwrap().permissions().mode() & 0o777, 0o600);
    assert!(!base.0.join("editing").exists());
}

#[test]
fn a_forwarded_request_is_recognized() {
    let with = |k: &str| forwarded(&HashMap::from([(k.to_string(), "10.0.0.1".to_string())]));
    for h in ["forwarded", "x-forwarded-for", "x-real-ip", "cf-connecting-ip", "via"] {
        assert!(with(h), "{h}");
    }
    assert!(!with("host"));
}

#[test]
fn a_changed_context_returns_after_a_restart_and_is_checked_like_a_new_entry() {
    let (base, model, mut cfg) = setup("registry-context");
    cfg.max_ctx = 8192; // the test model states no limit of its own
    let ctx = |c: &ServerConfig, id: &str| c.per_model.iter().find(|(k, _)| k == id).and_then(|(_, o)| o.max_ctx);
    let good = entry("good", &model.0);
    // the size of an added model may be stored before the model itself
    let sizes = "{\"context\":4096,\"id\":\"good\"}\n{\"context\":5000,\"id\":\"first\"}";
    publish(&base.0, "active", &format!("{sizes}\n{good}\n")).unwrap();
    let mut c = cfg.clone();
    assert_eq!(restore_from(&mut c, &base.0), Ok(false));
    assert_eq!((ctx(&c, "good"), ctx(&c, "first")), (Some(4096), Some(8192)), "whole KV chunks");

    for bad in [r#"{"context":0,"id":"first"}"#, r#"{"context":99999999999,"id":"first"}"#, r#"{"context":4096,"id":"gone"}"#] {
        publish(&base.0, "active", &format!("{bad}\n")).unwrap();
        let mut c = cfg.clone();
        assert_eq!(restore_from(&mut c, &base.0), Ok(false), "an accepted entry never stops the server");
        assert_eq!(ctx(&c, "first"), ctx(&cfg, "first"));
        publish(&base.0, "active", "").unwrap();
        publish(&base.0, "pending", &format!("{bad}\n")).unwrap();
        assert!(restore_from(&mut cfg.clone(), &base.0).is_err(), "a new one is refused: {bad}");
    }
}

/// What a start checks and what a load takes come from one lookup, for every family that runs whole on a card.
/// (The variables are those of a process, so each case has one of its own.)
#[cfg(target_os = "linux")]
#[test]
fn admission_counts_the_cards_that_the_load_takes() {
    use crate::engine::multi_card::seat::several;
    use crate::model_spec::ModelFamily::{Gemma4, Inkling2, MuseGlimmer, NemoChonk, Qwen35Dense, Qwen35Moe, Qwen4Moe};
    // (the launcher, which nothing starts here, tells such a process its case)
    const LAUNCHER: &str = "admission-test {pci} ";
    const TWO: &str = "01:00.0,02:00.0";
    let launch = std::env::var("GAUDIUM_CARD_LAUNCH").unwrap_or_default();
    let Some(case) = launch.strip_prefix(LAUNCHER) else {
        for (case, env) in [
            ("two", &[("GAUDIUM_CARDS", TWO)][..]),
            ("bad", &[("GAUDIUM_CARDS", "bad")]),
            ("one", &[("GAUDIUM_CARDS", " "), ("IG_PCI", TWO)]),
        ] {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "server::http_tests::registry_tests::admission_counts_the_cards_that_the_load_takes"])
                .env_remove("GAUDIUM_CARDS")
                .env_remove("IG_PCI")
                .env("GAUDIUM_CARD_LAUNCH", format!("{LAUNCHER}{case}"))
                .envs(env.iter().copied())
                .output()
                .unwrap();
            let said = String::from_utf8_lossy(&out.stdout);
            assert!(out.status.success() && said.contains("1 passed"), "{case}: {said}{}", String::from_utf8_lossy(&out.stderr));
        }
        return;
    };
    let e = build_embed_harness(&[("m", true, Some("last"))], 4096, 64, 1, Vec::new(), None);
    let mut cfg = e.h.state.cfg.clone();
    let dir = cfg.models[0].dir.clone();
    let mut of = |family, own: Option<&str>| {
        cfg.per_model = vec![("m".into(), ModelRunOptions { direct_family: family, cards: own.map(Into::into), ..Default::default() })];
        (cards_of(&cfg, "m"), several(&engine_config_of(&cfg, "m", &dir, 4096).0))
    };
    for family in [Qwen35Dense, Qwen35Moe, Qwen4Moe, MuseGlimmer, Gemma4, Inkling2] {
        let (counted, loads) = of(Some(family), None);
        match case {
            "two" => assert_eq!((counted, loads), (Ok(2), Ok(true)), "{family:?}"),
            "one" => assert_eq!((counted, loads), (Ok(1), Ok(false)), "{family:?}"),
            _ => assert!(counted.unwrap_err().contains("--cards <id>=<pci>") && loads.is_err(), "{family:?}"),
        }
        // its own list wins, also over one that is wrong
        assert_eq!(of(Some(family), Some("03:00.0")), (Ok(1), Ok(false)), "{family:?}");
        assert_eq!(of(Some(family), Some(TWO)), (Ok(2), Ok(true)), "{family:?}");
        let (counted, loads) = of(Some(family), Some(""));
        assert!(counted.is_err() && loads.is_err(), "{family:?}");
    }
    // one engine over its cards, and a model that no Direct owner loads
    assert_eq!(of(Some(NemoChonk), None).0, Ok(1));
    assert_eq!(of(None, None).0, Ok(1));
}

#[test]
fn a_choice_loads_at_the_start_that_tries_its_change_and_a_persons_model_at_the_others() {
    let (base, _model, _) = setup("registry-first");
    let pick = |model: &str| Pick { model: model.into(), disabled: 5, views: None, client: "tab-7".into(), person: true };
    let put = |name: &str, line: &str| publish(&base.0, name, line).unwrap();
    let last = || Some(pick("last"));
    // left behind by a change that was never written: gone, and nothing is loaded for it
    put("chosen", &pick("first").line());
    put("last", &pick("last").line());
    for _ in 0..2 {
        assert_eq!(read(&base.0), First { chosen: None, last: last() });
        put("pending", "");
    }
    put("chosen", &pick("first").line());
    assert_eq!(read(&base.0), First { chosen: Some(pick("first")), last: last() });
    assert_eq!(read(&base.0), First { chosen: None, last: last() }, "once");
    for bad in ["not json", "{}", r#"{"model":"last","disabled_taps":8}"#, r#"{"model":"last","live_views":8}"#] {
        put("chosen", bad);
        put("last", bad);
        assert_eq!(read(&base.0), First::default(), "{bad}");
        assert!(!base.0.join("chosen").exists());
    }

    let e = build_embed_harness(&[("first", false, None), ("last", false, None)], 4096, 64, 1, Vec::new(), None);
    let state = &e.h.state;
    let first = |chosen: Option<&str>, last: Option<&str>| First { chosen: chosen.map(pick), last: last.map(pick) };
    let asks = |f: First, lazy| state.ask_first_load(f, lazy).map(|a| (a.idx, a.why));
    assert_eq!(asks(first(None, None), false), Some((0, Why::Start)));
    assert_eq!(asks(first(Some("gone"), Some("gone")), false), Some((0, Why::Start)));
    assert_eq!(asks(first(None, Some("last")), false), Some((1, Why::Last)));
    assert_eq!(asks(first(Some("first"), Some("last")), false), Some((0, Why::Chosen(pick("first")))));
    // where loads wait for a request, only a change asks for one
    assert_eq!(asks(first(None, Some("last")), true), None);
    assert_eq!(asks(first(Some("last"), None), true), Some((1, Why::Chosen(pick("last")))));
    let available = crate::server::setup::available(state, 1);
    let s = state.slot.lock().unwrap();
    assert_eq!(s.resident_idx, Some(1));
    assert_eq!(s.disabled_taps[&1] & !available, 0);
    drop(s);

    // live_views round-trips through Pick::line and masks out unavailable views at start
    let with_views = Pick { model: "last".into(), disabled: 0, views: Some(7), client: "tab-7".into(), person: true };
    put("pending", "");
    put("chosen", &with_views.line());
    assert_eq!(read(&base.0).chosen, Some(with_views.clone()));
    assert_eq!(asks(First { chosen: Some(with_views), last: None }, true), Some((1, Why::Chosen(Pick { model: "last".into(), disabled: 0, views: Some(7), client: "tab-7".into(), person: true }))));
    let views_avail = crate::server::setup::views_available(state, 1);
    assert_eq!(state.slot.lock().unwrap().live_views[&1], 7 & views_avail);
}

#[test]
fn the_first_model_follows_a_remembered_one_that_failed_by_itself_and_nothing_else() {
    let e = build_embed_harness(&[("first", false, None), ("last", false, None)], 4096, 64, 1, Vec::new(), None);
    let state = &e.h.state;
    let never = || false;
    let fail = || state.ensure_loaded_using(1, true, &never, &|_| true, |_| Err("broken".into())).unwrap_err();
    let after = || state.after_failure(1);
    let next = || {
        let After::Load(idx, number) = after() else { panic!("the first model is not asked for") };
        let mut s = state.slot.lock().unwrap();
        assert!(idx == 0 && s.loads.stands(number));
        s.loads.withdraw_start();
        assert!(!s.loads.stands(number) && !s.loads.is_asked());
    };
    assert_eq!(fail(), "broken");
    assert_eq!(state.after_failure(0), After::Nothing, "not the model that failed");
    next();
    // somebody else is first; when they are done it is decided again
    state.slot.lock().unwrap().loads.ask(0, By::Screen, Some("tab-7"));
    assert_eq!(after(), After::Wait, "a pick that waits for the card");
    state.slot.lock().unwrap().loads.answered(0, &Ok(()));
    state.slot.lock().unwrap().waiting[1] = 1;
    assert_eq!(after(), After::Wait, "a chat waits for the broken model");
    state.slot.lock().unwrap().waiting[1] = 0;
    let block = state.cancel_turn_prefill();
    assert_eq!(after(), After::Wait, "a card operation waits");
    drop(block);
    next();
    // a park ends the load: the card stays released, before and after the park has it
    let (running, runs) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        let load = scope.spawn(move || {
            let ended = state.ensure_loaded_using(1, true, &never, &|_| true, |cfg| {
                running.send(()).unwrap();
                while !cfg.load_stop.asked() {
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
                Err("stopped".into())
            });
            (ended.unwrap_err(), state.after_failure(1))
        });
        runs.recv_timeout(std::time::Duration::from_secs(10)).unwrap();
        state.park(true, "parked by the test").unwrap();
        let (ended, then) = load.join().unwrap();
        // (`Wait` while the park still releases the card)
        assert!(ended == "stopped" && matches!(then, After::Wait | After::Nothing), "{ended} {then:?}");
    });
    assert_eq!(after(), After::Nothing);
    assert!(matches!(state.slot.lock().unwrap().lifecycle, Lifecycle::Parked));
}

/// Loads of a start that come to the card after somebody else: each case acts while the start's load waits for it.
#[test]
fn a_load_of_the_start_gives_way_to_what_is_asked_after_it() {
    let harness = || build_embed_harness(&[("first", false, None), ("last", false, None)], 4096, 64, 1, Vec::new(), None);
    let person = |model: &str| Pick { model: model.into(), disabled: 0, views: None, client: String::new(), person: true };
    let broken = |state: &AppState| state.ensure_loaded_using(1, true, &|| false, &|_| true, |_| Err("broken".into())).unwrap_err();
    // `meanwhile` runs while the load has to wait for the card
    let run = |state: &AppState, ask: Ask, meanwhile: &dyn Fn()| {
        std::thread::scope(|scope| {
            let op = state.card_op.lock().unwrap();
            let load = scope.spawn(move || state.load_first(ask));
            while state.turn.blockers.load(Ordering::SeqCst) == 0 {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            meanwhile();
            drop(op);
            load.join().unwrap();
        });
    };
    let last = |state: &AppState| state.ask_first_load(First { chosen: None, last: Some(person("last")) }, false).unwrap();
    let begun = |state: &AppState| state.slot.lock().unwrap().loads.json(|i| state.models[i].id.clone());

    // a pick, an unload: the start's load never begins
    let e = harness();
    let state = &e.h.state;
    let before = state.slot.lock().unwrap().lifecycle.clone();
    run(state, last(state), &|| state.slot.lock().unwrap().loads.ask(0, By::Screen, Some("tab-7")));
    assert!(begun(state).contains(r#""model":"first","by":"screen","client":"tab-7","active":true"#), "{}", begun(state));
    state.slot.lock().unwrap().loads.answered(0, &Ok(()));
    run(state, last(state), &|| state.slot.lock().unwrap().loads.withdraw_start());
    assert_eq!(begun(state), "null");
    assert_eq!(std::mem::discriminant(&state.slot.lock().unwrap().lifecycle), std::mem::discriminant(&before));
    // `/models/load` of another model notes no ask of its own: nothing stays shown as loading
    run(state, last(state), &|| state.slot.lock().unwrap().loads.picked(0));
    assert_eq!(begun(state), "null");
    // with nobody else there it loads
    run(state, last(state), &|| ());
    assert_eq!(state.slot.lock().unwrap().lifecycle, Lifecycle::Ready(1), "{}", begun(state));

    // the first model after a failure: not when something else came first
    let e = harness();
    let state = &e.h.state;
    broken(state);
    let After::Load(idx, number) = state.after_failure(1) else { panic!() };
    state.slot.lock().unwrap().lifecycle = Lifecycle::Parked;
    let ended = state.load_at_start(idx, number, Some(1));
    assert!(!ended && begun(state).contains(r#""model":"last""#), "{}", begun(state));
    assert!(!state.slot.lock().unwrap().loads.is_asked());
    broken(state);
    let After::Load(idx, number) = state.after_failure(1) else { panic!() };
    assert!(state.load_at_start(idx, number, Some(1)));
    assert_eq!(state.slot.lock().unwrap().lifecycle, Lifecycle::Ready(0));

    // an image model that came meanwhile stays, whether the first model is asked for already or not
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let mut e = harness();
        let mut none = e.h.state.cfg.clone();
        (none.models, none.per_model) = (Vec::new(), Vec::new());
        std::sync::Arc::get_mut(&mut e.h.state).unwrap().images = Some(crate::server::images::Service::scripted(none, Default::default()));
        let state = &e.h.state;
        broken(state);
        let After::Load(idx, number) = state.after_failure(1) else { panic!() };
        let images = state.images.as_ref().unwrap();
        images.set_resident("image");
        assert!(!state.load_at_start(idx, number, Some(1)) && images.resident());
        assert!(!state.slot.lock().unwrap().loads.is_asked());
        assert_eq!(state.after_failure(1), After::Nothing);
    }
}

#[test]
fn only_the_button_of_a_page_says_what_a_person_wants() {
    let from = |site: &str| HashMap::from([("sec-fetch-site".to_string(), site.to_string())]);
    let v = |s: &str| crate::json::parse_json(s).unwrap();
    let page = v(r#"{"action":"load","model":"a","client":"tab-7"}"#);
    assert!(by_person(&from("same-origin"), &page));
    assert!(!by_person(&HashMap::new(), &page), "a program that names a tab");
    assert!(!by_person(&from("cross-site"), &page) && !by_person(&from("none"), &page));
    assert!(!by_person(&from("same-origin"), &v(r#"{"action":"load","model":"a"}"#)));
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod direct_binding {
    use super::*;
    use crate::server::direct::{DirectAliases, DirectDefaults, Selection};
    use crate::server::registry::{add_with, publish, restore_from_with};

    fn write_checkpoint(dir: &Path, config: &str) {
        fs::create_dir_all(dir).unwrap();
        fs::write(dir.join("config.json"), config).unwrap();
        fs::write(
            dir.join("tokenizer.json"),
            crate::tokenizer::test_tokenizer_json(&[
                ("<|endoftext|>", true),
                ("<|im_start|>", true),
                ("<|im_end|>", true),
            ]),
        )
        .unwrap();
        fs::write(dir.join("model.safetensors"), [2, 0, 0, 0, 0, 0, 0, 0, b'{', b'}']).unwrap();
    }

    /// A DSpine drafter with the headers of its tensors, which the check of a load reads.
    fn write_dspine(dir: &Path) {
        write_checkpoint(dir, crate::engine::qwen3::spec::dspine::tests::CFG_8B);
        crate::engine::shared::drafts::dspine::write_test_headers(dir, None, None);
    }

    const QWEN3_CFG: &str = r#"{
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "attention_bias": false,
        "hidden_size": 4096,
        "intermediate_size": 12288,
        "num_hidden_layers": 36,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "vocab_size": 151936,
        "max_position_embeddings": 40960,
        "rms_norm_eps": 1e-6,
        "rope_scaling": null,
        "rope_theta": 1000000,
        "sliding_window": null,
        "tie_word_embeddings": false,
        "eos_token_id": 151645,
        "bos_token_id": 151643
    }"#;

    const GEMMA_ASSISTANT_CFG: &str = r#"{
        "architectures": ["Gemma4AssistantForCausalLM"],
        "backbone_hidden_size": 5376,
        "centroid_intermediate_top_k": 32,
        "model_type": "gemma4_assistant",
        "num_centroids": 2048,
        "tie_word_embeddings": true,
        "use_ordered_embeddings": false,
        "text_config": {
            "attention_bias": false,
            "attention_k_eq_v": true,
            "chunk_size_feed_forward": 0,
            "enable_moe_block": false,
            "global_head_dim": 512,
            "head_dim": 256,
            "hidden_activation": "gelu_pytorch_tanh",
            "hidden_size": 1024,
            "hidden_size_per_layer_input": 0,
            "intermediate_size": 8192,
            "is_encoder_decoder": false,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            "model_type": "gemma4_text",
            "num_attention_heads": 32,
            "num_global_key_value_heads": 4,
            "num_hidden_layers": 4,
            "num_key_value_heads": 16,
            "num_kv_shared_layers": 4,
            "rms_norm_eps": 1e-06,
            "rope_parameters": {
                "full_attention": {"partial_rotary_factor": 0.25, "rope_theta": 1000000.0, "rope_type": "proportional"},
                "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}
            },
            "sliding_window": 1024,
            "tie_word_embeddings": true,
            "use_double_wide_mlp": false,
            "vocab_size": 262144,
            "vocab_size_per_layer_input": 0
        }
    }"#;

    fn direct_site(label: &str) -> (Dir, PathBuf, PathBuf, PathBuf, PathBuf, PathBuf, ServerConfig) {
        let root = Dir(std::env::temp_dir().join(format!("gaudium-reg-direct-{label}-{}", std::process::id())));
        let _ = fs::remove_dir_all(&root.0);
        let models_dir = root.0.join("models");
        let reg = root.0.join("registry");
        fs::create_dir_all(&models_dir).unwrap();
        fs::create_dir_all(&reg).unwrap();
        fs::write(reg.join("roots"), models_dir.to_str().unwrap()).unwrap();

        let q3_dir = models_dir.join("q3");
        write_checkpoint(&q3_dir, QWEN3_CFG);
        let mg_dir = models_dir.join("glimmer");
        write_checkpoint(&mg_dir, &crate::engine::muse_glimmer::tests::glimmer_15_config());
        let q4_dir = models_dir.join("q4");
        crate::engine::qwen4::direct::fp8_request(&q4_dir);
        fs::write(
            q4_dir.join("tokenizer.json"),
            crate::tokenizer::test_tokenizer_json(&[("<|endoftext|>", true)]),
        )
        .unwrap();
        fs::write(q4_dir.join("model.safetensors"), [2, 0, 0, 0, 0, 0, 0, 0, b'{', b'}']).unwrap();

        let q3_h6 = root.0.join("q3.h6");
        let common_h6 = root.0.join("common.h6");
        fs::write(&q3_h6, b"q3").unwrap();
        fs::write(&common_h6, b"common").unwrap();

        let e = build_embed_harness(&[("first", false, None)], 65_536, 64, 1, Vec::new(), None);
        let mut cfg = e.h.state.cfg.clone();
        cfg.mock_engine = None;
        cfg.max_ctx = 65_536;
        cfg.models = vec![ModelSpecEntry { id: "first".into(), dir: q3_dir.clone() }];
        cfg.per_model = vec![(
            "first".into(),
            ModelRunOptions {
                max_ctx: Some(8192),
                parallel: Some(1),
                ..Default::default()
            },
        )];
        (root, reg, q3_dir, mg_dir, q3_h6, common_h6, cfg)
    }

    fn add_line(id: &str, dir: &Path, ctx: u64) -> String {
        format!(r#"{{"id":"{id}","path":"{}","draft":"","context":{ctx}}}"#, dir.display())
    }

    /// A restored second alias sharing a checkpoint binds to the family's Direct owner
    /// before Phase 2 restores its saved context and format entries, preserving per-family
    /// H6/NIC and existing aliases.
    #[test]
    fn restored_second_alias_sharing_checkpoint_binds_before_context_and_formats() {
        let (root, reg, q3_dir, mg_dir, q3_h6, common_h6, mut cfg) = direct_site("shared-alias");
        let q3_nic = root.0.join("q3-nic");
        let stock_nic = root.0.join("stock-nic");
        fs::create_dir_all(&q3_nic).unwrap();
        fs::create_dir_all(&stock_nic).unwrap();
        let img_dir = root.0.join("models/image");
        fs::create_dir_all(&img_dir).unwrap();
        fs::write(img_dir.join("model_index.json"), "{}").unwrap();
        cfg.models.push(ModelSpecEntry { id: "picture".into(), dir: img_dir });

        // Restore a second alias sharing `q3_dir` AND a MuseGlimmer alias from a new family,
        // with saved context and format entries for both newly added aliases.
        let mg_formats = r#"{"formats":{"weights":"fp8","keys":"bf16","values":"fp8","drafter":"none","draft":null},"id":"mg-added"}"#;
        let active = format!(
            "{}\n{}\n{{\"context\":16384,\"id\":\"first-copy\"}}\n{{\"context\":16384,\"id\":\"mg-added\"}}\n{mg_formats}\n",
            add_line("first-copy", &q3_dir, 8192),
            add_line("mg-added", &mg_dir, 8192),
        );
        publish(&reg, "active", &active).unwrap();

        let ids = ["first".to_string()];
        let owners = [
            Some(DirectAliases { ids: &ids, h6: q3_h6.clone(), profile: Some(q3_nic.clone()) }),
            None, None, None, None, None,
        ];
        let defaults = DirectDefaults {
            h6: Some(common_h6.clone()),
            stock_nic: Some(stock_nic.clone()),
            ..Default::default()
        };
        let mut sel = Selection::from_owners(&owners, defaults, None, None);
        assert_eq!(restore_from_with(&mut cfg, &reg, Some(&mut sel)), Ok(false));

        // Exact per-family H6/NIC preserved for the shared-checkpoint Qwen3 alias;
        // common H6 + stock NIC applied to the newly activated MuseGlimmer family;
        // image alias stays isolated and unbound.
        assert_eq!(sel.owner_for("first"), Some((ModelFamily::Qwen35Dense, q3_h6.clone(), Some(q3_nic.clone()))));
        assert_eq!(sel.owner_for("first-copy"), Some((ModelFamily::Qwen35Dense, q3_h6, Some(q3_nic))));
        assert_eq!(sel.owner_for("mg-added"), Some((ModelFamily::MuseGlimmer, common_h6, Some(stock_nic))));
        assert_eq!(sel.owner_for("picture"), None);

        // Saved context and formats evaluated against the newly bound Direct owners.
        let ctx_of = |id: &str| cfg.per_model.iter().find(|(k, _)| k == id).and_then(|(_, o)| o.max_ctx);
        assert_eq!(ctx_of("first"), Some(8192));
        assert_eq!(ctx_of("first-copy"), Some(16384));
        assert_eq!(ctx_of("mg-added"), Some(16384));
        let mg_opts = &cfg.per_model.iter().find(|(k, _)| k == "mg-added").unwrap().1;
        assert_eq!(mg_opts.precision, Some(crate::engine::fp8_graph::WeightPrecision::Fp8All));
        assert_eq!(mg_opts.kv_fp8_values, Some(true));
        assert!(mg_opts.started.is_some());
    }

    #[test]
    fn restored_direct_alias_keeps_its_formats_and_dfusion_file() {
        use crate::dfusion::{Arguments, Origin, Saved};
        use crate::{engine::fp8_graph::WeightPrecision, decisions::KvDtype};

        let (root, reg, _, _, q3_h6, common_h6, mut cfg) = direct_site("alias-head");
        let q4_dir = root.0.join("models/q4");
        // A native FP8 checkpoint defaults to FP8 experts. Restoring BF16 must change that load.
        let config_file = q4_dir.join("config.json");
        let config = fs::read_to_string(&config_file).unwrap();
        let config = config.replacen('{', r#"{"quantization_config":{"quant_method":"fp8"},"#, 1);
        fs::write(config_file, config).unwrap();
        let spec = crate::engine::model_spec(&q4_dir).unwrap();
        assert_eq!(WeightPrecision::Auto.of_checkpoint(&spec), WeightPrecision::HybridMoeFp8);
        let heads = root.0.join("heads");
        let file = heads.join("saved.dfusion");
        fs::create_dir(&heads).unwrap();

        let mut args = Arguments::default();
        args.set("--dfusion-file", heads.join("default.dfusion").display().to_string()).unwrap();
        let options = args.finish().unwrap().unwrap();
        cfg.dfusion = Some(options.clone());

        let mut seed = crate::engine::EngineConfig::new(q4_dir.clone(), root.0.clone());
        (seed.max_ctx, seed.lanes) = (4096, 2);
        seed.precision = WeightPrecision::Bf16;
        let fit = crate::server::fusion::fit(options, &seed, 1).unwrap();
        fit.save_new(&file);

        let formats = r#"{"formats":{"weights":"bf16","keys":"bf16","values":"bf16","drafter":"none","draft":null},"id":"saved"}"#;
        let head = r#"{"head":"saved.dfusion","id":"saved"}"#;
        let add = format!(r#"{{"id":"saved","path":"{}","draft":"","context":8192,"parallel":2}}"#, q4_dir.display());
        publish(&reg, "active", &format!("{add}\n{formats}\n{head}\n")).unwrap();

        let ids = ["first".into()];
        let defaults = DirectDefaults { h6: Some(common_h6.clone()), ..Default::default() };
        let mut sel = Selection::from_owners(&q3_owner(&ids, q3_h6.clone()), defaults, None, None);
        assert_eq!(restore_from_with(&mut cfg, &reg, Some(&mut sel)), Ok(false));
        assert_eq!(ids_of(&cfg), ["first", "saved"]);
        assert_eq!(sel.owner_for("first"), Some((ModelFamily::Qwen35Dense, q3_h6, None)));
        assert_eq!(sel.owner_for("saved"), Some((ModelFamily::Qwen4Moe, common_h6, None)));

        let _selection = crate::server::direct::scope_selection(&sel);
        let (load, cards) = crate::server::direct::load_as_run(&cfg, "saved").unwrap().unwrap();
        assert_eq!(cards, 1);
        assert_eq!((load.precision, load.kv_dtype, load.lanes), (WeightPrecision::Bf16, KvDtype::KvBf16, 2));
        assert_eq!(ctx_of(&cfg, "saved"), Some(8192));
        assert_eq!(load.max_ctx, 4096);
        assert!(load.spec.is_none());
        crate::server::fusion::settle(&mut cfg, true).unwrap();
        let options = cfg.dfusion.as_ref().unwrap();
        assert_eq!(options.model.as_deref(), Some("saved"));
        assert_eq!(options.file, file);
        assert!(options.origin == Origin::Kept);
        assert_eq!(options.off, None);
        let saved = Saved::read(&file, options).unwrap().unwrap();
        crate::server::fusion::fit(options.clone(), &load, cards).unwrap().check(&saved).unwrap();
    }

    /// Without a common H6 override, a registry trial adding another family fails and rolls back
    /// instead of borrowing another family's H6; Qwen4 never borrows stock_nic.
    #[test]
    fn missing_common_h6_rejects_other_family_and_rolls_back_trial() {
        let (root, reg, q3_dir, mg_dir, q3_h6, common_h6, cfg) = direct_site("no-common-h6");
        let stock_nic = root.0.join("stock-nic");
        fs::create_dir_all(&stock_nic).unwrap();
        let q4_dir = root.0.join("models/q4");

        // Accepted active adds a second Qwen3 alias (valid with --q3-direct alone).
        let accepted = format!("{}\n", add_line("q3-second", &q3_dir, 8192));
        publish(&reg, "active", &accepted).unwrap();
        // Trial tries to add MuseGlimmer when no common H6 is configured.
        publish(&reg, "pending", &format!("{accepted}{}\n", add_line("mg-new", &mg_dir, 8192))).unwrap();

        let ids = ["first".to_string()];
        let owners = [
            Some(DirectAliases { ids: &ids, h6: q3_h6.clone(), profile: None }),
            None, None, None, None, None,
        ];
        let mut trial_sel = Selection::from_owners(&owners, DirectDefaults::default(), None, None);
        let mut trial_cfg = cfg.clone();
        let err = restore_from_with(&mut trial_cfg, &reg, Some(&mut trial_sel)).unwrap_err();
        assert!(err.contains("Direct needs an H6 file") && err.contains("--mg-direct"), "{err}");

        // Next start rolls back cleanly to `active` (only `first` and `q3-second`).
        let mut rolled_sel = Selection::from_owners(&owners, DirectDefaults::default(), None, None);
        let mut rolled_cfg = cfg.clone();
        assert_eq!(restore_from_with(&mut rolled_cfg, &reg, Some(&mut rolled_sel)), Ok(false));
        assert_eq!(ids_of(&rolled_cfg), ["first", "q3-second"]);
        assert_eq!(rolled_sel.owner_for("q3-second"), Some((ModelFamily::Qwen35Dense, q3_h6, None)));
        assert_eq!(rolled_sel.owner_for("mg-new"), None);

        // Qwen4 bound via common H6 must never inherit `--direct-nic` (stock_nic).
        let mut q4_sel = Selection::from_owners(
            &owners,
            DirectDefaults {
                h6: Some(common_h6.clone()),
                stock_nic: Some(stock_nic),
                ..Default::default()
            },
            None,
            None,
        );
        let mut q4_cfg = cfg.clone();
        q4_sel.bind_added(&mut q4_cfg, "q4-reg", &q4_dir).unwrap();
        assert_eq!(q4_sel.owner_for("q4-reg"), Some((ModelFamily::Qwen4Moe, common_h6, None)));
    }

    fn ids_of(cfg: &ServerConfig) -> Vec<&str> {
        cfg.models.iter().map(|m| m.id.as_str()).collect()
    }

    #[test]
    fn registration_refuses_weight_patch_for_missing_tensor() {
        if alone_with(&[(ALONE_KEY, "register-default-weight-patch")]).is_some() {
            return;
        }
        let patches = Dir(std::env::temp_dir().join(format!("gaudium-register-patch-{}", std::process::id())));
        fs::create_dir(&patches.0).unwrap();
        let file = patches.0.join("default.json");
        fs::write(&file, br#"{"format":"gaudium-patch-1","name":"inherited","weights":[{"tensor":"missing.weight","op":"zero"}]}"#).unwrap();
        let mut args = vec!["gaudium".into(), crate::weight_patch::FLAG.into(), file.to_str().unwrap().into()];
        let mut options = crate::weight_patch::Options::default();
        assert!(options.take_one(&mut args).unwrap());
        options.install(Some("--serve")).unwrap();

        let (_root, reg, q3_dir, _, h6, _, cfg) = direct_site("invalid-register-patch");
        let ids = ["first".into()];
        let owners = [Some(DirectAliases { ids: &ids, h6, profile: None }), None, None, None, None, None];
        let selection = Selection::from_owners(&owners, DirectDefaults::default(), None, None);
        let request = json::parse_json(&add_line("new", &q3_dir, 8192)).unwrap();
        let formats = json::parse_json(r#"{"weights":"bf16","keys":"bf16","values":"bf16","drafter":"none"}"#).unwrap();
        for formats in [None, Some(&formats)] {
            let result = crate::server::registry::register_with_capacity(
                &cfg, &reg, &request, Some(&mut selection.clone()), formats, &[], &|| Ok(()),
                &|_, _| Ok(Some(crate::engine::direct_hbm::TEST_CARD_BYTES)),
            );
            let err = result.unwrap_err();
            assert!(err.contains("new: weight patch 'inherited': the checkpoint has no tensor 'missing.weight'"), "{err}");
        }
    }

    /// Management preflight (`add_with(..., admit_now = true)`) rejects duplicates, image models,
    /// drafter-only checkpoints, invalid Direct contexts, missing H6, and non-Direct live servers,
    /// while preserving prior per-model CLI options when merging an alias.
    #[test]
    fn management_preflight_validates_direct_and_preserves_prior_per_model_options() {
        let (root, reg, q3_dir, _mg_dir, q3_h6, _common_h6, cfg) = direct_site("preflight");
        let img_dir = root.0.join("models/img");
        fs::create_dir_all(&img_dir).unwrap();
        fs::write(img_dir.join("model_index.json"), "{}").unwrap();
        let asst_dir = root.0.join("models/assistant");
        write_checkpoint(&asst_dir, GEMMA_ASSISTANT_CFG);

        let ids = ["first".to_string()];
        let owners = [
            Some(DirectAliases { ids: &ids, h6: q3_h6.clone(), profile: None }),
            None, None, None, None, None,
        ];
        let base_sel = Selection::from_owners(&owners, DirectDefaults::default(), None, None);
        let parse = |s: &str| json::parse_json(s).unwrap();

        // Valid Qwen3 addition at 8192 passes Direct preflight.
        let mut ok_cfg = cfg.clone();
        let mut ok_sel = base_sel.clone();
        add_with(&mut ok_cfg, &reg, &parse(&add_line("second", &q3_dir, 8192)), Some(&mut ok_sel), true).unwrap();
        assert_eq!(ok_sel.owner_for("second"), Some((ModelFamily::Qwen35Dense, q3_h6.clone(), None)));

        // Non-multiple-of-4096 context is rejected at Direct preflight (not deferred to card open).
        let mut bad_ctx = cfg.clone();
        let mut bad_sel = base_sel.clone();
        assert!(add_with(&mut bad_ctx, &reg, &parse(&add_line("bad-ctx", &q3_dir, 2048)), Some(&mut bad_sel), true).is_err());

        // Image checkpoint, Gemma4Assistant, and case-insensitive duplicate (including image alias) are rejected.
        let mut with_img = cfg.clone();
        with_img.models.push(ModelSpecEntry { id: "Pic".into(), dir: img_dir.clone() });
        for (line, needle) in [
            (add_line("img-reg", &img_dir, 4096), "Image models"),
            (add_line("asst-reg", &asst_dir, 4096), "drafter, not a standalone checkpoint"),
            (add_line("FIRST", &q3_dir, 4096), "already registered"),
            (add_line("pic", &q3_dir, 4096), "already registered"),
        ] {
            let err = add_with(&mut with_img.clone(), &reg, &parse(&line), Some(&mut base_sel.clone()), true).unwrap_err();
            assert!(err.contains(needle), "{line} -> {err}");
        }

        // Live non-mock server without Direct selection never falls back to graph runtime.
        let err = add_with(&mut cfg.clone(), &reg, &parse(&add_line("no-owner", &q3_dir, 4096)), None, true).unwrap_err();
        assert!(err.contains("missing Direct owner"), "{err}");

        // Missing H6 file on disk is rejected at preflight.
        let missing_h6 = root.0.join("gone.h6");
        let bad_owners = [
            Some(DirectAliases { ids: &ids, h6: missing_h6, profile: None }),
            None, None, None, None, None,
        ];
        let mut missing_sel = Selection::from_owners(&bad_owners, DirectDefaults::default(), None, None);
        let err = add_with(&mut cfg.clone(), &reg, &parse(&add_line("second", &q3_dir, 4096)), Some(&mut missing_sel), true).unwrap_err();
        assert!(err.contains("needs an H6 file"), "{err}");

        // Prior per-model CLI options for a registered alias are merged and preserved, not shadowed.
        // With 2 lanes and FP8 KV, Qwen3 Direct requires >= 8192 positions per lane (16384 total).
        let mut prior_cfg = cfg.clone();
        prior_cfg.per_model.push((
            "prior-alias".into(),
            ModelRunOptions {
                kv_dtype: Some(crate::decisions::KvDtype::KvFp8),
                switch_hold_secs: Some(45),
                parallel: Some(2),
                ..Default::default()
            },
        ));
        let mut prior_sel = base_sel.clone();
        add_with(&mut prior_cfg, &reg, &parse(&add_line("prior-alias", &q3_dir, 16384)), Some(&mut prior_sel), true).unwrap();
        let matches: Vec<_> = prior_cfg.per_model.iter().filter(|(k, _)| k == "prior-alias").collect();
        assert_eq!(matches.len(), 1, "must merge instead of pushing a duplicate per_model entry");
        assert_eq!(matches[0].1.kv_dtype, Some(crate::decisions::KvDtype::KvFp8));
        assert_eq!(matches[0].1.switch_hold_secs, Some(45));
        assert_eq!(matches[0].1.parallel, Some(2));
        assert_eq!(matches[0].1.max_ctx, Some(16384));
    }

    /// `run_routed_server` rejects an unassigned CLI text alias and a conflicting explicit
    /// assignment before any card open, calibration, or registry restore.
    #[test]
    fn routed_server_rejects_missing_or_conflicting_owners_before_card_or_calibration() {
        if alone_with(&[(ALONE_KEY, "owners-precheck")]).is_some() {
            return;
        }
        let (_root, _reg, q3_dir, mg_dir, q3_h6, _common_h6, mut cfg) = direct_site("owners-precheck");
        cfg.models.push(ModelSpecEntry { id: "unassigned".into(), dir: mg_dir });
        let ids = ["first".to_string()];
        let owners = [
            Some(DirectAliases { ids: &ids, h6: q3_h6.clone(), profile: None }),
            None, None, None, None, None,
        ];
        let err = crate::server::run_routed_server(cfg.clone(), owners, None, None).unwrap_err();
        assert!(err.contains("missing Direct owner for alias 'unassigned'"), "{err}");

        // Conflicting explicit family (assigning Qwen3 checkpoint to Qwen4) is rejected without switching.
        let mut one = cfg;
        one.models = vec![ModelSpecEntry { id: "first".into(), dir: q3_dir }];
        let q4_owners = [
            None,
            Some(DirectAliases { ids: &ids, h6: q3_h6, profile: None }),
            None, None, None, None,
        ];
        let err = crate::server::run_routed_server(one, q4_owners, None, None).unwrap_err();
        assert!(err.contains("conflicts with the checkpoint") && err.contains("--q3-direct"), "{err}");
    }

    /// Registry reload validates Qwen4 reader/schedule against each alias's effective lane
    /// count across pending trials, accepted active skips (including Phase 2 load entries),
    /// CLI-over-registration `--parallel <id>=N` overrides, and default selector-free startups.
    #[test]
    fn q4_registry_reload_enforces_reader_and_schedule_per_alias_parallel_count() {
        let (root, reg, _q3_dir, _mg_dir, _q3_h6, common_h6, mut cfg) = direct_site("q4-reload-opts");
        let q4_dir = root.0.join("models/q4");
        cfg.kernels_dir = PathBuf::new();
        cfg.vision = false;
        cfg.models = vec![ModelSpecEntry { id: "q4-one".into(), dir: q4_dir.clone() }];
        cfg.per_model = vec![(
            "q4-one".into(),
            ModelRunOptions {
                max_ctx: Some(4096),
                parallel: Some(1),
                ..Default::default()
            },
        )];
        let ids = ["q4-one".to_string()];
        let owners = [
            None,
            Some(DirectAliases { ids: &ids, h6: common_h6.clone(), profile: None }),
            None, None, None, None,
        ];
        let add_q4 = |id: &str, ctx: u64, par: Option<u64>| match par {
            Some(n) => format!(
                r#"{{"id":"{id}","path":"{}","draft":"","context":{ctx},"parallel":{n}}}"#,
                q4_dir.display()
            ),
            None => format!(
                r#"{{"id":"{id}","path":"{}","draft":"","context":{ctx}}}"#,
                q4_dir.display()
            ),
        };

        // 1. Explicit reports+token on a 1-lane server rejects a pending multi-lane Qwen4 trial
        // and rolls back to active on the next start.
        let sel_token = Selection::from_owners(
            &owners,
            DirectDefaults::default(),
            Some("reports"),
            Some("token"),
        );
        publish(&reg, "active", "").unwrap();
        publish(&reg, "pending", &format!("{}\n", add_q4("q4-batch", 8192, Some(2)))).unwrap();
        let err = restore_from_with(&mut cfg.clone(), &reg, Some(&mut sel_token.clone())).unwrap_err();
        assert!(err.contains("Direct alias q4-batch") && err.contains("Qwen4 Direct batch"), "{err}");
        let mut rolled_cfg = cfg.clone();
        let mut rolled_sel = sel_token.clone();
        assert_eq!(restore_from_with(&mut rolled_cfg, &reg, Some(&mut rolled_sel)), Ok(false));
        assert_eq!(ids_of(&rolled_cfg), ["q4-one"]);
        assert_eq!(rolled_sel.owner_for("q4-batch"), None);

        // 2. An accepted active multi-lane Qwen4 entry (even with a Phase 2 context line) is
        // skipped cleanly under explicit reports+token without leaking into cfg or selection,
        // while the options pass for a 1-lane alias. Its plan then reads the kernel objects, on the
        // mock engine too: without them this entry is skipped as well.
        let active_with_phase2 = format!(
            "{}\n{{\"context\":16384,\"id\":\"q4-batch\"}}\n{}\n",
            add_q4("q4-batch", 8192, Some(2)),
            add_q4("q4-single", 4096, Some(1)),
        );
        publish(&reg, "active", &active_with_phase2).unwrap();
        let mut mock_cfg = cfg.clone();
        mock_cfg.mock_engine = Some(100.0);
        let mut act_sel = sel_token.clone();
        assert_eq!(restore_from_with(&mut mock_cfg, &reg, Some(&mut act_sel)), Ok(false));
        assert_eq!(act_sel.owner_for("q4-batch"), None);
        match act_sel.owner_for("q4-single") {
            Some(owner) => {
                assert_eq!(owner, (ModelFamily::Qwen4Moe, common_h6.clone(), None));
                assert_eq!(ids_of(&mock_cfg), ["q4-one", "q4-single"]);
            }
            None => assert_eq!(ids_of(&mock_cfg), ["q4-one"]),
        }
        // Live (non-mock) reload also skips `q4-batch` cleanly at Phase 1 without leaking it;
        // `q4-single` passes reader/schedule validation (succeeding if kernel objects exist, or
        // reaching kernel-object planning rather than a reader/schedule refusal).
        let mut live_sel = sel_token.clone();
        let mut live_cfg = cfg.clone();
        live_sel.bind_added(&mut live_cfg, "q4-single", &q4_dir).unwrap();
        assert_eq!(
            live_sel.owner_for("q4-single"),
            Some((ModelFamily::Qwen4Moe, common_h6.clone(), None))
        );
        publish(&reg, "active", "").unwrap();
        for mock_engine in [None, Some(100.0)] {
            publish(&reg, "pending", &format!("{}\n", add_q4("q4-single", 4096, Some(1)))).unwrap();
            let mut next = ServerConfig { mock_engine, ..cfg.clone() };
            match restore_from_with(&mut next, &reg, Some(&mut sel_token.clone())) {
                Ok(true) => {}
                Err(err) => assert!(
                    err.contains("direct_embedp_gaudi2.o"),
                    "1-lane Qwen4 with reports+token should pass reader/schedule validation: {err}"
                ),
                Ok(false) => panic!("pending trial must report trial=true"),
            }
        }

        // 3. CLI-over-registration lane precedence: prior CLI `--parallel q4-prior=2` is enforced
        // even when the registry JSON omits `"parallel"` or requests `"parallel": 1`, while prior
        // CLI `--parallel q4-cli-one=1` overrides JSON `"parallel": 2` and passes as 1-lane.
        publish(&reg, "active", "").unwrap();
        for json_par in [None, Some(1)] {
            publish(&reg, "pending", &format!("{}\n", add_q4("q4-prior", 8192, json_par))).unwrap();
            let mut prior_cfg = cfg.clone();
            prior_cfg.per_model.push((
                "q4-prior".into(),
                ModelRunOptions { parallel: Some(2), ..Default::default() },
            ));
            let err = restore_from_with(&mut prior_cfg, &reg, Some(&mut sel_token.clone())).unwrap_err();
            assert!(
                err.contains("Direct alias q4-prior") && err.contains("Qwen4 Direct batch"),
                "{json_par:?} -> {err}"
            );
        }
        publish(&reg, "pending", &format!("{}\n", add_q4("q4-cli-one", 4096, Some(2)))).unwrap();
        let mut cli_one_cfg = cfg.clone();
        cli_one_cfg.per_model.push((
            "q4-cli-one".into(),
            ModelRunOptions { parallel: Some(1), ..Default::default() },
        ));
        match restore_from_with(&mut cli_one_cfg, &reg, Some(&mut sel_token.clone())) {
            Ok(true) => {}
            Err(err) => assert!(
                err.contains("direct_embedp_gaudi2.o"),
                "CLI --parallel=1 override should pass reader/schedule validation as 1-lane: {err}"
            ),
            Ok(false) => panic!("pending trial must report trial=true"),
        }

        // 4. Default without selectors accepts both single-lane and multi-lane Qwen4 registry additions.
        let sel_default = Selection::from_owners(&owners, DirectDefaults::default(), None, None);
        publish(&reg, "pending", &format!("{}\n", add_q4("q4-batch", 16_384, Some(2)))).unwrap();
        let mut ok_cfg = cfg.clone();
        let mut ok_sel = sel_default.clone();
        assert_eq!(restore_from_with(&mut ok_cfg, &reg, Some(&mut ok_sel)), Ok(true));
        assert_eq!(ids_of(&ok_cfg), ["q4-one", "q4-batch"]);
        assert_eq!(
            ok_sel.owner_for("q4-batch"),
            Some((ModelFamily::Qwen4Moe, common_h6.clone(), None))
        );

        // 5. Direct reload with bogus or diagnostic selectors rejects added Qwen4 aliases (1-lane
        // or 2-lane) and Phase 2 context updates on existing multi-lane Qwen4 aliases.
        for (reader, schedule, needle) in [
            (None, Some("bogus"), "--q4-direct-plan needs"),
            (Some("reports"), Some("windowed"), "(1-lane)"),
        ] {
            let bad_sel = Selection::from_owners(&owners, DirectDefaults::default(), reader, schedule);
            publish(&reg, "pending", &format!("{}\n", add_q4("q4-added", 4096, Some(1)))).unwrap();
            let err = restore_from_with(&mut cfg.clone(), &reg, Some(&mut bad_sel.clone())).unwrap_err();
            assert!(err.contains(needle), "{reader:?} {schedule:?} -> {err}");
        }
        let mut batch_cfg = cfg;
        batch_cfg.per_model[0].1.parallel = Some(2);
        batch_cfg.per_model[0].1.max_ctx = Some(8192);
        let bad_batch_sel = Selection::from_owners(&owners, DirectDefaults::default(), None, Some("bogus"));
        publish(&reg, "pending", "{\"context\":16384,\"id\":\"q4-one\"}\n").unwrap();
        let err = restore_from_with(&mut batch_cfg, &reg, Some(&mut bad_batch_sel.clone())).unwrap_err();
        assert!(err.contains("--q4-direct-plan needs"), "{err}");
    }

    /// `routes_of` directly validates Qwen4 reader/schedule across multi-lane, mixed-lane,
    /// single-lane, mixed-family, membership, and empty/absent Qwen4 owner cases.
    #[test]
    fn routes_of_validates_q4_reader_and_schedule_across_lane_counts_and_membership() {
        use crate::server::direct::{routes_of, Route};
        let (root, _reg, q3_dir, _mg_dir, _q3_h6, h6, mut base) = direct_site("q4-routes-opts");
        let q4_dir = root.0.join("models/q4");
        base.kernels_dir = PathBuf::new();
        base.vision = false;
        base.parallel = 1;
        base.models = vec![
            ModelSpecEntry { id: "a".into(), dir: q4_dir.clone() },
            ModelSpecEntry { id: "b".into(), dir: q4_dir.clone() },
        ];
        let ids = vec!["a".to_string(), "b".to_string()];
        let q4_owners = || [None, Some(DirectAliases { ids: &ids, h6: h6.clone(), profile: None }), None, None, None, None];

        // 1. Both multi-lane (server default --parallel 2 and per-alias overrides):
        // default (None, None) plans Q4Batch routes; any explicit selector or bogus value fails closed.
        for cfg in [
            ServerConfig {
                parallel: 2,
                per_model: vec![
                    ("a".into(), ModelRunOptions { max_ctx: Some(8192), ..Default::default() }),
                    ("b".into(), ModelRunOptions { max_ctx: Some(8192), ..Default::default() }),
                ],
                ..base.clone()
            },
            ServerConfig {
                parallel: 1,
                per_model: vec![
                    ("a".into(), ModelRunOptions { max_ctx: Some(8192), parallel: Some(2), ..Default::default() }),
                    ("b".into(), ModelRunOptions { max_ctx: Some(8192), parallel: Some(2), ..Default::default() }),
                ],
                ..base.clone()
            },
        ] {
            let routes = routes_of(&cfg, q4_owners(), None, None, false).unwrap();
            assert!(matches!(routes.get("a"), Some(Route::Q4Batch { .. })));
            assert!(matches!(routes.get("b"), Some(Route::Q4Batch { .. })));
            for (reader, schedule, needle) in [
                (None, Some("bogus"), "--q4-direct-plan needs"),
                (Some("bogus"), None, "--q4-direct-g2r1 needs"),
                (None, Some("token"), "--q4-direct-plan token needs --q4-direct-g2r1 reports"),
                (Some("parallel"), Some("token"), "--q4-direct-plan token needs --q4-direct-g2r1 reports"),
                (Some("reports"), None, "Qwen4 Direct batch"),
                (Some("parallel"), None, "Qwen4 Direct batch"),
                (Some("reports"), Some("windowed"), "Qwen4 Direct batch"),
                (None, Some("fused"), "Qwen4 Direct batch"),
                (Some("reports"), Some("token"), "Qwen4 Direct batch"),
            ] {
                let err = routes_of(&cfg, q4_owners(), reader, schedule, false)
                    .err()
                    .unwrap_or_else(|| panic!("expected err for {reader:?} {schedule:?}"));
                assert!(err.contains(needle), "{reader:?} {schedule:?} -> {err}");
            }
        }

        // Helper: 1-lane Qwen4 `verifier_bytes` reads kernel objects after passing option,
        // geometry, and format validation; without built objects it stops at the object read.
        let assert_passed_q4_options = |res: Result<std::collections::BTreeMap<String, Route>, String>, check: &dyn Fn(&std::collections::BTreeMap<String, Route>)| {
            match res {
                Ok(routes) => check(&routes),
                Err(err) => assert!(
                    err.contains("direct_embedp_gaudi2.o"),
                    "expected Qwen4 reader/schedule validation to pass, got: {err}"
                ),
            }
        };

        // 2. Mixed lane counts (a=1, b=2 via server default 1 + b=2 or server default 2 + a=1):
        for cfg in [
            ServerConfig {
                parallel: 1,
                per_model: vec![
                    ("a".into(), ModelRunOptions { max_ctx: Some(4096), ..Default::default() }),
                    ("b".into(), ModelRunOptions { max_ctx: Some(8192), parallel: Some(2), ..Default::default() }),
                ],
                ..base.clone()
            },
            ServerConfig {
                parallel: 2,
                per_model: vec![
                    ("a".into(), ModelRunOptions { max_ctx: Some(4096), parallel: Some(1), ..Default::default() }),
                    ("b".into(), ModelRunOptions { max_ctx: Some(8192), ..Default::default() }),
                ],
                ..base.clone()
            },
        ] {
            assert_passed_q4_options(routes_of(&cfg, q4_owners(), None, None, false), &|routes| {
                assert!(matches!(routes.get("a"), Some(Route::Qwen4 { .. })));
                assert!(matches!(routes.get("b"), Some(Route::Q4Batch { .. })));
            });
            let err = routes_of(&cfg, q4_owners(), Some("reports"), Some("token"), false)
                .err()
                .unwrap();
            assert!(err.contains("Direct alias b") && err.contains("Qwen4 Direct batch"), "{err}");
            let err = routes_of(&cfg, q4_owners(), None, Some("bogus"), false).err().unwrap();
            assert!(err.contains("--q4-direct-plan needs"), "{err}");
        }

        // 3. Single-lane Qwen4 aliases (including per-alias override under --parallel 2):
        for cfg in [
            ServerConfig {
                parallel: 1,
                per_model: vec![
                    ("a".into(), ModelRunOptions { max_ctx: Some(4096), ..Default::default() }),
                    ("b".into(), ModelRunOptions { max_ctx: Some(4096), ..Default::default() }),
                ],
                ..base.clone()
            },
            ServerConfig {
                parallel: 2,
                per_model: vec![
                    ("a".into(), ModelRunOptions { max_ctx: Some(4096), parallel: Some(1), ..Default::default() }),
                    ("b".into(), ModelRunOptions { max_ctx: Some(4096), parallel: Some(1), ..Default::default() }),
                ],
                ..base.clone()
            },
        ] {
            for (reader, schedule) in [(None, None), (Some("reports"), Some("token"))] {
                assert_passed_q4_options(routes_of(&cfg, q4_owners(), reader, schedule, false), &|routes| {
                    assert!(matches!(routes.get("a"), Some(Route::Qwen4 { .. })));
                    assert!(matches!(routes.get("b"), Some(Route::Qwen4 { .. })));
                });
            }
            for (reader, schedule) in [(Some("reports"), Some("windowed")), (Some("parallel"), None), (Some("reports"), None)] {
                let err = routes_of(&cfg, q4_owners(), reader, schedule, false).err().unwrap();
                assert!(err.contains("(1-lane)"), "{reader:?} {schedule:?} -> {err}");
            }
        }

        // 4. Multi-lane non-Qwen4 alias beside single-lane Qwen4 alias preserves reports+token.
        let mut mixed_fam = base.clone();
        mixed_fam.parallel = 2;
        mixed_fam.models = vec![
            ModelSpecEntry { id: "q3".into(), dir: q3_dir },
            ModelSpecEntry { id: "a".into(), dir: q4_dir },
        ];
        mixed_fam.per_model = vec![
            ("q3".into(), ModelRunOptions { max_ctx: Some(16_384), ..Default::default() }),
            ("a".into(), ModelRunOptions { max_ctx: Some(4096), parallel: Some(1), ..Default::default() }),
        ];
        let q3_ids = vec!["q3".to_string()];
        let q4_one = vec!["a".to_string()];
        assert_passed_q4_options(
            routes_of(
                &mixed_fam,
                [
                    Some(DirectAliases { ids: &q3_ids, h6: h6.clone(), profile: None }),
                    Some(DirectAliases { ids: &q4_one, h6: h6.clone(), profile: None }),
                    None, None, None, None,
                ],
                Some("reports"),
                Some("token"),
                false,
            ),
            &|routes| {
                assert!(matches!(routes.get("q3"), Some(Route::Q3Batch { .. })));
                assert!(matches!(routes.get("a"), Some(Route::Qwen4 { .. })));
            },
        );

        // 5. Direct membership check and empty/absent Qwen4 owner checks on `routes_of`.
        let ghost = vec!["ghost".to_string()];
        let err = routes_of(
            &base,
            [None, Some(DirectAliases { ids: &ghost, h6: h6.clone(), profile: None }), None, None, None, None],
            None,
            None,
            false,
        )
        .err()
        .unwrap();
        assert!(err.contains("missing Direct alias"), "{err}");
        let empty: Vec<String> = Vec::new();
        for owners in [
            [None, None, None, None, None, None],
            [None, Some(DirectAliases { ids: &empty, h6, profile: None }), None, None, None, None],
        ] {
            let err = routes_of(&base, owners, Some("reports"), Some("token"), false).err().unwrap();
            assert!(err.contains("Qwen4 schedule flags require --q4-direct-model"), "{err}");
        }
    }

    /// `run_routed_server` rejects unsupported Qwen4 reader/schedule settings before
    /// `first_scales::ensure` calibration or filesystem side effects (`view::clear_left`).
    #[test]
    fn run_routed_server_rejects_q4_options_before_calibration_or_side_effects() {
        let (root, _reg, _q3_dir, _mg_dir, _q3_h6, h6, mut cfg) = direct_site("q4-precal");
        let q4_dir = root.0.join("models/q4");
        let q3_fp8 = root.0.join("models/q3-fp8");
        let queue_dir = root.0.join("queue");
        let cache_dir = root.0.join("cache");
        fs::create_dir_all(&queue_dir).unwrap();
        fs::create_dir_all(&cache_dir).unwrap();
        write_checkpoint(
            &q3_fp8,
            r#"{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","quantization_config":{"quant_method":"fp8"},"hidden_size":4096,"intermediate_size":12288,"num_hidden_layers":36,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"vocab_size":151936}"#,
        );
        // Stale weight-patch marker proves `view::clear_left` does not run on rejected options
        // (and IS cleared when the positive control passes option preflight).
        let view_dir = crate::weight_patch::view::place(Some(&cache_dir));
        let stale = view_dir.join("gaudium-edited-stale");
        fs::create_dir_all(&stale).unwrap();
        fs::write(stale.join("in-use"), b"").unwrap();

        cfg.vision = false;
        cfg.parallel = 1;
        cfg.cache_dir = Some(cache_dir);
        cfg.card_queue = Some(CardQueueConfig {
            dir: queue_dir,
            owner: "test/owner".into(),
            lease_min: 10,
            lane: CardLane::User,
            limits: crate::core::card_share::IdleLimits {
                yield_s: 60,
                pause_s: 30,
                fair_s: 30,
                release_s: 120,
                max_wait_s: 120,
            },
            control: CardControl::Scan(root.0.join("unused-scan")),
            beat_s: 30,
            release_wait_s: 60,
            recheck_s: 15,
            tool: root.0.join("unused-queue-tool"),
        });
        cfg.models = vec![
            ModelSpecEntry { id: "q3".into(), dir: q3_fp8 },
            ModelSpecEntry { id: "a".into(), dir: q4_dir.clone() },
            ModelSpecEntry { id: "b".into(), dir: q4_dir },
        ];
        cfg.per_model = vec![
            ("q3".into(), ModelRunOptions { max_ctx: Some(4096), parallel: Some(1), ..Default::default() }),
            ("a".into(), ModelRunOptions { max_ctx: Some(8192), parallel: Some(2), ..Default::default() }),
            ("b".into(), ModelRunOptions { max_ctx: Some(8192), parallel: Some(2), ..Default::default() }),
        ];
        let q3_ids = vec!["q3".to_string()];
        let q4_ids = vec!["a".to_string(), "b".to_string()];
        let owners = || [
            Some(DirectAliases { ids: &q3_ids, h6: h6.clone(), profile: None }),
            Some(DirectAliases { ids: &q4_ids, h6: h6.clone(), profile: None }),
            None, None, None, None,
        ];

        for (reader, schedule, needle) in [
            (None, Some("bogus"), "--q4-direct-plan needs"),
            (Some("bogus"), None, "--q4-direct-g2r1 needs"),
            (None, Some("token"), "--q4-direct-plan token needs --q4-direct-g2r1 reports"),
            (Some("reports"), Some("windowed"), "Qwen4 Direct batch"),
            (Some("parallel"), None, "Qwen4 Direct batch"),
            (Some("reports"), Some("token"), "Qwen4 Direct batch"),
        ] {
            let err = crate::server::run_routed_server(cfg.clone(), owners(), reader, schedule).unwrap_err();
            assert!(err.contains(needle), "{reader:?} {schedule:?} -> {err}");
            assert!(
                !err.contains("activation scales") && !err.contains("--q4-direct-nic"),
                "must fail before pre-calibration preflight and first_scales::ensure: {err}"
            );
            assert!(stale.exists(), "must fail before view::clear_left side effect");
        }

        // Mixed lanes (a=1, b=2) with explicit reports+token also fails before calibration.
        let mut mixed = cfg.clone();
        mixed.per_model[1].1.parallel = Some(1);
        let err = crate::server::run_routed_server(mixed, owners(), Some("reports"), Some("token")).unwrap_err();
        assert!(err.contains("Direct alias b") && err.contains("Qwen4 Direct batch"), "{err}");
        assert!(!err.contains("activation scales") && !err.contains("--q4-direct-nic"), "{err}");
        assert!(stale.exists());

        // Control: default (None, None) passes Qwen4 option validation and reaches the
        // calibration gate (`preflight_alias_firmware` -> `first_scales::ensure`).
        if crate::engine::fp8_pack::configured_act(&crate::engine::EngineConfig::new(
            cfg.models[0].dir.clone(),
            cfg.kernels_dir.clone(),
        ))
        .is_none()
        {
            let err = crate::server::run_routed_server(cfg, owners(), None, None).unwrap_err();
            assert!(!stale.exists(), "control should pass preflight and run view::clear_left");
            assert!(
                err.contains("activation scales") || err.contains("--q4-direct-nic"),
                "control should reach calibration gate: {err}"
            );
        }
    }

    /// A managed start without a Qwen4 alias on the command line keeps its Qwen4 selectors until the
    /// registry has bound its models. Wrong values still fail before `pending` is read.
    #[test]
    fn managed_q4_selectors_wait_for_the_restored_owner() {
        const KEY: &str = "GAUDIUM_MODEL_REGISTRY";
        let reg = std::env::var(KEY).unwrap_or_else(|_| {
            let name = format!("gaudium-reg-q4-late-owner-{}", std::process::id());
            std::env::temp_dir().join(name).to_str().unwrap().to_string()
        });
        if alone_with(&[(KEY, &reg)]).is_some() {
            return;
        }
        let (root, _, _, _, q3_h6, common_h6, mut cfg) = direct_site("q4-late-owner");
        let reg = Dir(PathBuf::from(reg));
        fs::create_dir_all(&reg.0).unwrap();
        fs::write(reg.0.join("roots"), root.0.join("models").to_str().unwrap()).unwrap();
        let cache_dir = root.0.join("cache");
        let stale = crate::weight_patch::view::place(Some(&cache_dir)).join("gaudium-edited-stale");
        fs::create_dir_all(&stale).unwrap();
        fs::write(stale.join("in-use"), b"").unwrap();
        cfg.cache_dir = Some(cache_dir);
        cfg.vision = false;
        cfg.kernels_dir = PathBuf::new();
        let ids = ["first".to_string()];
        let q4 = root.0.join("models/q4");
        let late = |lanes: u64| {
            format!(r#"{{"id":"late","path":"{}","draft":"","context":8192,"parallel":{lanes}}}"#, q4.display())
        };
        let (pending, trial) = (reg.0.join("pending"), reg.0.join("trial"));
        let start = |reader, schedule, line: &str| {
            let _ = fs::remove_file(&trial);
            fs::write(&pending, line).unwrap();
            let defaults = DirectDefaults { h6: Some(common_h6.clone()), ..Default::default() };
            crate::server::run_routed_server_with_defaults(
                cfg.clone(), q3_owner(&ids, q3_h6.clone()), defaults, reader, schedule,
            )
            .unwrap_err()
        };

        for (reader, schedule, needle) in [
            (None, Some("bogus"), "--q4-direct-plan needs"),
            (Some("bogus"), None, "--q4-direct-g2r1 needs"),
            (None, Some("token"), "--q4-direct-plan token needs --q4-direct-g2r1 reports"),
        ] {
            let err = start(reader, schedule, &late(1));
            assert!(err.contains(needle), "{reader:?} {schedule:?}: {err}");
            assert!(pending.exists() && !trial.exists(), "a wrong value must not consume pending");
        }

        // The restored alias decides by its own lanes.
        let err = start(Some("reports"), Some("token"), &late(2));
        assert!(err.contains("Direct alias late") && err.contains("Qwen4 Direct batch"), "{err}");
        assert!(!pending.exists() && trial.exists() && stale.exists());
        // One lane takes the pair, so its admission gets as far as reading the missing kernels.
        let err = start(Some("reports"), Some("token"), &late(1));
        assert!(err.contains("Direct alias late: read ") && err.contains(".o:"), "{err}");
        assert!(!pending.exists() && trial.exists());

        // No restored alias takes the pair: the start is refused before calibration. (The mock engine
        // skips only the weight patches, which the library tests keep for a model that is not here.)
        cfg.mock_engine = Some(60.0);
        let _ = fs::remove_file(&trial);
        fs::write(&pending, "").unwrap();
        let defaults = DirectDefaults { h6: Some(common_h6.clone()), ..Default::default() };
        let err = crate::server::run_routed_server_with_defaults(
            cfg, q3_owner(&ids, q3_h6), defaults, Some("reports"), Some("token"),
        )
        .unwrap_err();
        assert!(err.contains("Qwen4") && err.contains("require"), "{err}");
    }

    /// Finding 1: an accepted deferred alias whose checkpoint changes to an unsupported geometry
    /// (causing both saved load settings and base registration to fail) is removed transactionally
    /// from `cfg` and `Selection` so healthy aliases still start; a new trial with the same
    /// broken geometry fails and rolls back.
    #[test]
    fn stale_accepted_deferred_alias_is_removed_transactionally_without_blocking_restart() {
        let (root, reg, q3_dir, _mg_dir, q3_h6, common_h6, cfg) = direct_site("stale-accepted");
        let bad_mg_dir = root.0.join("models/stale-mg");
        // Unsupported MuseGlimmer geometry passes ModelSpec::validate and DirectTarget,
        // but fails Direct MuseGlimmer admission (`descriptor`).
        let orig_mg_cfg = crate::engine::muse_glimmer::tests::glimmer_15_config();
        let bad_mg_cfg = orig_mg_cfg.replace(r#""intermediate_size": 19968"#, r#""intermediate_size": 16384"#);
        assert_ne!(bad_mg_cfg, orig_mg_cfg);
        write_checkpoint(&bad_mg_dir, &bad_mg_cfg);

        let stale_add = add_line("stale-mg", &bad_mg_dir, 8192);
        let stale_ctx = r#"{"context":16384,"id":"stale-mg"}"#;
        let stale_fmt = r#"{"formats":{"weights":"fp8","keys":"bf16","values":"fp8","drafter":"none","draft":null},"id":"stale-mg"}"#;
        let healthy_add = add_line("healthy-q3", &q3_dir, 8192);
        let active = format!("{stale_add}\n{stale_ctx}\n{stale_fmt}\n{healthy_add}\n");
        publish(&reg, "active", &active).unwrap();

        let ids = ["first".to_string()];
        let owners = [
            Some(DirectAliases { ids: &ids, h6: q3_h6.clone(), profile: None }),
            None, None, None, None, None,
        ];
        let defaults = DirectDefaults {
            h6: Some(common_h6.clone()),
            ..Default::default()
        };
        let mut sel = Selection::from_owners(&owners, defaults.clone(), None, None);
        let mut restored = cfg.clone();
        assert_eq!(restore_from_with(&mut restored, &reg, Some(&mut sel)), Ok(false));

        // Failed accepted alias and its newly created MuseGlimmer family owner are gone.
        assert_eq!(ids_of(&restored), ["first", "healthy-q3"]);
        assert!(restored.per_model.iter().all(|(k, _)| k != "stale-mg"));
        assert_eq!(sel.owner_for("stale-mg"), None);
        assert!(sel.as_owners()[2].is_none(), "empty MuseGlimmer family slot must be cleared");
        assert_eq!(sel.owner_for("healthy-q3"), Some((ModelFamily::Qwen35Dense, q3_h6, None)));

        // Resulting config + selection pass full Direct planning cleanly for the healthy aliases.
        let mut planned_cfg = restored.clone();
        let final_owners = sel.as_owners();
        crate::server::direct::prepare(&mut planned_cfg, final_owners.each_ref().map(Option::as_ref)).unwrap();
        let routes = crate::server::direct::planned_routes(
            &mut planned_cfg,
            final_owners,
            [None, None],
            None,
            Some(crate::engine::direct_hbm::TEST_CARD_BYTES),
        )
        .unwrap();
        assert!(routes.contains_key("first") && routes.contains_key("healthy-q3") && !routes.contains_key("stale-mg"));

        // As a NEW trial in `pending`, the same broken alias with deferred saved context must fail.
        publish(&reg, "active", &format!("{healthy_add}\n")).unwrap();
        publish(&reg, "pending", &format!("{healthy_add}\n{stale_add}\n{stale_ctx}\n")).unwrap();
        let mut trial_sel = Selection::from_owners(&owners, defaults, None, None);
        let err = restore_from_with(&mut cfg.clone(), &reg, Some(&mut trial_sel)).unwrap_err();
        assert!(err.contains("Muse-Glimmer-1.5-30B"), "{err}");
    }

    /// Finding 2: registration preflight enforces `cards_of` and the embedding single-card
    /// restriction before writing `pending` or calibrating.
    #[test]
    fn registration_preflight_rejects_invalid_cards_and_multi_card_embedding() {
        let (root, reg, q3_dir, _mg_dir, q3_h6, _common_h6, cfg) = direct_site("cards-preflight");
        let emb_dir = root.0.join("models/q3-emb");
        let emb_cfg = QWEN3_CFG
            .replace("Qwen3ForCausalLM", "Qwen3VLForEmbedding")
            .replace(r#""model_type": "qwen3""#, r#""model_type": "qwen3vl""#);
        write_checkpoint(&emb_dir, &emb_cfg);

        let ids = ["first".to_string()];
        let owners = [
            Some(DirectAliases { ids: &ids, h6: q3_h6, profile: None }),
            None, None, None, None, None,
        ];
        let parse = |s: &str| json::parse_json(s).unwrap();

        // Invalid per-alias card lists (malformed or duplicate PCI) are refused at preflight.
        for bad_cards in ["not-a-pci", "01:00.0,01:00.0"] {
            let mut c = cfg.clone();
            c.per_model.push((
                "bad-cards".into(),
                ModelRunOptions {
                    cards: Some(bad_cards.into()),
                    ..Default::default()
                },
            ));
            let mut sel = Selection::from_owners(&owners, DirectDefaults::default(), None, None);
            let err = add_with(&mut c, &reg, &parse(&add_line("bad-cards", &q3_dir, 8192)), Some(&mut sel), true)
                .unwrap_err();
            assert!(err.contains("bad-cards"), "{bad_cards} -> {err}");
        }

        // Embedding alias under a two-card server default is refused at preflight.
        let defaults = DirectDefaults {
            cards: Some("01:00.0,02:00.0".into()),
            ..Default::default()
        };
        let mut sel = Selection::from_owners(&owners, defaults, None, None);
        let err = add_with(&mut cfg.clone(), &reg, &parse(&add_line("emb-alias", &emb_dir, 8192)), Some(&mut sel), true)
            .unwrap_err();
        assert!(
            err.contains("emb-alias")
                && (err.contains("runs on one card") || err.contains("GAUDIUM_CARD_LAUNCH")),
            "{err}"
        );
    }

    /// Findings 3 & 5: round-tripping the actual generated registry record preserves a later
    /// CLI `--parallel alias=2` override, AND registering while a temporary CLI `--parallel alias=2`
    /// is active serializes the requested `parallel: 1` so removing the CLI override restores 1 lane.
    #[test]
    fn generated_registry_record_preserves_later_cli_parallel_override() {
        let (_root, reg, q3_dir, _mg_dir, q3_h6, _common_h6, cfg) = direct_site("roundtrip-parallel");
        let ids = ["first".to_string()];
        let owners = [
            Some(DirectAliases { ids: &ids, h6: q3_h6, profile: None }),
            None, None, None, None, None,
        ];
        let base_sel = Selection::from_owners(&owners, DirectDefaults::default(), None, None);
        let req = json::parse_json(&add_line("rt-alias", &q3_dir, 16384)).unwrap();

        // Register while a temporary CLI `--parallel rt-alias=2` override is already active:
        // validation uses effective 2 lanes, but the persisted record still stores requested `parallel: 1`.
        let mut with_temp_cli = cfg.clone();
        with_temp_cli.per_model.push((
            "rt-alias".into(),
            ModelRunOptions {
                parallel: Some(2),
                kv_dtype: Some(crate::decisions::KvDtype::KvFp8),
                ..Default::default()
            },
        ));
        let record = add_with(&mut with_temp_cli, &reg, &req, Some(&mut base_sel.clone()), true).unwrap();
        assert_eq!(
            with_temp_cli.per_model.iter().find(|(k, _)| k == "rt-alias").unwrap().1.parallel,
            Some(2),
            "temporary CLI override must remain effective during the current check"
        );
        assert!(record.contains(r#""parallel":1"#), "temporary CLI override must not be baked into record: {record}");
        publish(&reg, "active", &format!("{record}\n")).unwrap();

        // Restart WITH CLI `--parallel rt-alias=2` and `--kv-cache rt-alias=fp8`: CLI wins.
        let mut with_cli = cfg.clone();
        with_cli.per_model.push((
            "rt-alias".into(),
            ModelRunOptions {
                parallel: Some(2),
                kv_dtype: Some(crate::decisions::KvDtype::KvFp8),
                ..Default::default()
            },
        ));
        let mut sel = base_sel.clone();
        assert_eq!(restore_from_with(&mut with_cli, &reg, Some(&mut sel)), Ok(false));
        let own = &with_cli.per_model.iter().find(|(k, _)| k == "rt-alias").unwrap().1;
        assert_eq!(own.parallel, Some(2));
        assert_eq!(own.kv_dtype, Some(crate::decisions::KvDtype::KvFp8));
        assert_eq!(own.max_ctx, Some(16384));

        // Restart AFTER removing the temporary CLI override: reverts to requested `parallel: 1`.
        let mut without_cli = cfg;
        let mut sel = base_sel;
        assert_eq!(restore_from_with(&mut without_cli, &reg, Some(&mut sel)), Ok(false));
        let own = &without_cli.per_model.iter().find(|(k, _)| k == "rt-alias").unwrap().1;
        assert_eq!(own.parallel, Some(1));
        assert_eq!(own.max_ctx, Some(16384));
    }

    /// Finding 4: a rejected speculative registration never leaves `nic::options::several_models()`
    /// flipped to `true` on a single-model running server.
    #[test]
    fn failed_speculative_registration_restores_several_models_policy() {
        let (_root, reg, q3_dir, _mg_dir, q3_h6, _common_h6, cfg) = direct_site("several-scope");
        assert_eq!(cfg.models.len(), 1);
        let ids = ["first".to_string()];
        let owners = [
            Some(DirectAliases { ids: &ids, h6: q3_h6, profile: None }),
            None, None, None, None, None,
        ];
        let base_sel = Selection::from_owners(&owners, DirectDefaults::default(), None, None);
        let bad_req = json::parse_json(&add_line("rejected-second", &q3_dir, 2048)).unwrap();

        crate::nic::options::planned_apart(|| {
            crate::nic::options::set_several_models(false);
            assert!(!crate::nic::options::several_models());
            let mut next = cfg.clone();
            let mut sel = base_sel.clone();
            let err = add_with(&mut next, &reg, &bad_req, Some(&mut sel), true).unwrap_err();
            assert!(err.contains("multiple of 4096"), "{err}");
            assert!(
                !crate::nic::options::several_models(),
                "failed speculative registration must not leak several_models=true"
            );
        });
    }

    fn write_nano_checkpoint(dir: &Path) {
        let spec = crate::engine::nemochonk::spec::tests::nano_spec_for_tests();
        fs::create_dir_all(dir).unwrap();
        fs::write(
            dir.join("params.json"),
            crate::engine::nemochonk::spec::tests::NANO_PARAMS,
        )
        .unwrap();
        let entries: Vec<String> = spec
            .all_tensors()
            .iter()
            .map(|t| format!(r#"{}:"model.safetensors""#, crate::json::quote_json(&t.name)))
            .collect();
        fs::write(
            dir.join("consolidated.safetensors.index.json"),
            format!(r#"{{"weight_map":{{{}}}}}"#, entries.join(",")),
        )
        .unwrap();
        fs::write(dir.join("model.safetensors"), [2, 0, 0, 0, 0, 0, 0, 0, b'{', b'}']).unwrap();
        fs::write(
            dir.join("tokenizer.json"),
            crate::tokenizer::test_tokenizer_json(&[("<|endoftext|>", true)]),
        )
        .unwrap();
    }

    /// Registry admission depends on the complete candidate model set, never line order:
    /// on a registry-only startup with `--ghost-drafts`, `[nemo, gemma]` and `[gemma, nemo]`
    /// both succeed, while `nemo` alone is refused. Also verifies speculative NemoChonk
    /// NIC-policy planning never contaminates live `LOAD_NOTES`.
    #[test]
    fn registry_admission_is_independent_of_entry_order_and_isolates_load_notes() {
        let (root, reg, _q3_dir, _mg_dir, _q3_h6, common_h6, mut cfg) = direct_site("order-indep");
        let nemo_dir = root.0.join("models/nano");
        write_nano_checkpoint(&nemo_dir);
        let gemma_dir = root.0.join("models/gemma");
        let gemma_cfg = crate::engine::gemma4::tests::b31_config()
            .replacen(r#""vocab_size""#, r#""max_position_embeddings": 262144, "vocab_size""#, 1);
        write_checkpoint(&gemma_dir, &gemma_cfg);

        // Registry-only startup (no CLI models) with --ghost-drafts; give `nano` its own PCI card.
        cfg.models.clear();
        cfg.per_model = vec![(
            "nano".into(),
            ModelRunOptions {
                cards: Some("01:00.0".into()),
                ..Default::default()
            },
        )];
        cfg.ghost_drafts = true;
        cfg.max_ctx = 65_536;

        let defaults = DirectDefaults {
            h6: Some(common_h6),
            nemochonk_transport: Some(crate::engine::nemochonk::cards::transport::TransportConfig::default()),
            ..Default::default()
        };
        let empty_owners: [Option<DirectAliases<'_>>; 6] = Default::default();
        let nemo_line = add_line("nano", &nemo_dir, 8192);
        let gemma_line = add_line("gemma", &gemma_dir, 8192);

        // Sole NemoChonk with --ghost-drafts is refused as a single-model trial.
        publish(&reg, "active", "").unwrap();
        publish(&reg, "pending", &format!("{nemo_line}\n")).unwrap();
        let mut sole_sel = Selection::from_owners(&empty_owners, defaults.clone(), None, None);
        let err = restore_from_with(&mut cfg.clone(), &reg, Some(&mut sole_sel)).unwrap_err();
        assert!(err.contains("--ghost-drafts"), "{err}");

        // Both orders ([nano, gemma] and [gemma, nano]) bind all candidates before admission
        // and keep both aliases cleanly.
        let notes_before = crate::nic::options::load_notes();
        for (label, content) in [
            ("nemo-first", format!("{nemo_line}\n{gemma_line}\n")),
            ("gemma-first", format!("{gemma_line}\n{nemo_line}\n")),
        ] {
            publish(&reg, "active", &content).unwrap();
            let mut sel = Selection::from_owners(&empty_owners, defaults.clone(), None, None);
            let mut restored = cfg.clone();
            assert_eq!(restore_from_with(&mut restored, &reg, Some(&mut sel)), Ok(false), "{label}");
            let mut got = ids_of(&restored);
            got.sort();
            assert_eq!(got, ["gemma", "nano"], "{label}");
            assert!(sel.owner_for("nano").is_some() && sel.owner_for("gemma").is_some(), "{label}");
        }

        // Speculative multi-card NemoChonk NIC policy inside `planned_apart` never contaminates
        // live global `LOAD_NOTES`.
        crate::nic::options::planned_apart(|| {
            crate::nic::options::set_several_models(true);
            let decision = crate::engine::multi_card::nic_policy::check_and_note_process_nic_policy(
                2,
                crate::engine::nemochonk::cards::transport::TransportKind::NicRawDb,
                "nano",
                true,
            )
            .unwrap();
            assert!(!decision.options_off.is_empty());
        });
        assert_eq!(
            crate::nic::options::load_notes(),
            notes_before,
            "speculative NIC policy notes must never leak into live LOAD_NOTES"
        );
    }

    /// The real management registration handler (`registry::handle_in`) runs the firmware lane
    /// preflight callback for multi-lane Qwen4 aliases (including first-load FP8 without an
    /// activation-scale table) and staged profile checks before writing `pending` or `chosen`.
    #[test]
    fn management_handler_runs_qwen4_lane_and_profile_preflight_before_writing_pending() {
        use std::sync::atomic::{AtomicBool, Ordering};
        if alone_with(&[(ALONE_KEY, "handler-preflight")]).is_some() {
            return;
        }

        let (root, reg, q3_dir, mg_dir, q3_h6, common_h6, _) = direct_site("handler-preflight");
        let q4_dir = root.0.join("models/q4");
        let q4_fp8_dir = root.0.join("models/q4-fp8-first");
        crate::engine::qwen4::direct::fp8_request(&q4_fp8_dir);
        let _ = fs::remove_file(q4_fp8_dir.join("act.txt"));
        fs::copy(q4_dir.join("tokenizer.json"), q4_fp8_dir.join("tokenizer.json")).unwrap();
        fs::copy(
            q4_dir.join("model.safetensors"),
            q4_fp8_dir.join("model.safetensors"),
        )
        .unwrap();

        let mut e = build_embed_harness(&[("first", false, None)], 65_536, 64, 1, Vec::new(), None);
        {
            let state = Arc::get_mut(&mut e.h.state).unwrap();
            state.cfg.mock_engine = None;
            state.cfg.max_ctx = 65_536;
            state.cfg.models = vec![ModelSpecEntry { id: "first".into(), dir: q3_dir.clone() }];
            state.cfg.per_model = vec![(
                "first".into(),
                ModelRunOptions { max_ctx: Some(8192), parallel: Some(1), ..Default::default() },
            )];
            state.comparison = Some(crate::server::direct::Comparison::Aliases(BTreeMap::from([(
                "first".into(),
                crate::server::direct::Route::DSpine {
                    h6: q3_h6.clone(),
                    profile: None,
                    bytes: 1,
                    images: false,
                },
            )])));
        }

        let req = crate::server::http_io::HttpRequest {
            method: "POST".into(),
            target: "/v1/chat/completions/control".into(),
            path: "/v1/chat/completions/control".into(),
            query: HashMap::new(),
            headers: HashMap::from([
                ("content-type".into(), "application/json".into()),
                ("sec-fetch-site".into(), "same-origin".into()),
            ]),
            body: Vec::new(),
            streamed: None,
        };

        // Case A: Multi-lane Qwen4 alias (`parallel: 2`, `profile: None`) with a failing
        // offline firmware lane preflight callback must run the callback, return 400 and leave
        // `pending` absent.
        let ids = ["first".to_string()];
        let owners = [
            Some(DirectAliases { ids: &ids, h6: q3_h6.clone(), profile: None }),
            None, None, None, None, None,
        ];
        let sel = Selection::from_owners(
            &owners,
            DirectDefaults { h6: Some(common_h6.clone()), ..Default::default() },
            None,
            None,
        );
        let _scoped = crate::server::direct::scope_selection(&sel);
        let q4_req = json::parse_json(&format!(
            r#"{{"action":"register","id":"q4-lanes","path":"{}","draft":"","context":16384,"parallel":2}}"#,
            q4_dir.display()
        ))
        .unwrap();
        let out = Arc::new(Mutex::new(Vec::new()));
        let mut conn = crate::server::conn::Conn::memory(Arc::clone(&out));
        let ran_bf16 = AtomicBool::new(false);
        let failing_lanes = || {
            ran_bf16.store(true, Ordering::SeqCst);
            Err("inherited firmware failed lane preflight".to_string())
        };
        crate::server::registry::handle_in(&e.h.state, &req, true, &mut conn, "register", &q4_req, &reg, &failing_lanes);
        let reply = String::from_utf8(out.lock().unwrap().clone()).unwrap();
        assert!(ran_bf16.load(Ordering::SeqCst), "lane preflight callback must run");
        assert!(reply.starts_with("HTTP/1.1 400"), "{reply}");
        assert!(reply.contains("inherited firmware failed lane preflight"), "{reply}");
        assert!(!reg.join("pending").exists(), "failed preflight must not publish pending");
        assert!(!reg.join("chosen").exists(), "failed preflight must not publish chosen");

        // Case A2: First-load FP8 (`Fp8All`, not expert-only `Fp8`) two-lane Qwen4 without an
        // activation-scale table and without a card queue must pass `first_scales::needed`, run
        // the real pre-calibration memory-plan + lane preflight callback, and refuse `pending`.
        let mut q4_fp8_probe = crate::engine::EngineConfig::new(q4_fp8_dir.clone(), PathBuf::new());
        q4_fp8_probe.precision = crate::engine::fp8_graph::WeightPrecision::Fp8All;
        assert!(
            crate::engine::first_scales::needed(&q4_fp8_probe),
            "Case A2 fixture must require first-load FP8 scale calibration"
        );
        {
            let state = Arc::get_mut(&mut e.h.state).unwrap();
            state.cfg.card_queue = None;
            state.cfg.per_model.push((
                "q4-fp8-lanes".into(),
                ModelRunOptions {
                    precision: Some(crate::engine::fp8_graph::WeightPrecision::Fp8All),
                    ..Default::default()
                },
            ));
        }
        let q4_fp8_req = json::parse_json(&format!(
            r#"{{"action":"register","id":"q4-fp8-lanes","path":"{}","draft":"","context":16384,"parallel":2}}"#,
            q4_fp8_dir.display()
        ))
        .unwrap();
        let out_fp8 = Arc::new(Mutex::new(Vec::new()));
        let mut conn_fp8 = crate::server::conn::Conn::memory(Arc::clone(&out_fp8));
        let ran_fp8 = AtomicBool::new(false);
        let failing_fp8_lanes = || {
            ran_fp8.store(true, Ordering::SeqCst);
            Err("first-load fp8 firmware failed lane preflight".to_string())
        };
        crate::server::registry::handle_in(
            &e.h.state,
            &req,
            true,
            &mut conn_fp8,
            "register",
            &q4_fp8_req,
            &reg,
            &failing_fp8_lanes,
        );
        let reply_fp8 = String::from_utf8(out_fp8.lock().unwrap().clone()).unwrap();
        assert!(
            ran_fp8.load(Ordering::SeqCst),
            "first-load FP8 registration must run Qwen4 lane preflight callback"
        );
        assert!(reply_fp8.starts_with("HTTP/1.1 400"), "{reply_fp8}");
        assert!(
            reply_fp8.contains("first-load fp8 firmware failed lane preflight"),
            "{reply_fp8}"
        );
        assert!(!reg.join("pending").exists(), "first-load FP8 failing preflight must not publish pending");
        assert!(!reg.join("chosen").exists(), "first-load FP8 failing preflight must not publish chosen");
        {
            let state = Arc::get_mut(&mut e.h.state).unwrap();
            state.cfg.per_model.retain(|(k, _)| k != "q4-fp8-lanes");
        }

        // Case B: Staged NIC profile check runs during registration preflight and inspects the
        // staged profile directory itself (using MuseGlimmer, whose `stock::preflight` checks
        // `images/eng_gaudium_nic.bin` directly without an H6 short-circuit).
        let bad_profile = root.0.join("bad-stock-profile");
        fs::create_dir_all(bad_profile.join("images")).unwrap();
        fs::write(
            bad_profile.join("images").join("eng_gaudium_nic.bin"),
            b"short",
        )
        .unwrap();
        let prof_sel = Selection::from_owners(
            &owners,
            DirectDefaults {
                h6: Some(common_h6),
                stock_nic: Some(bad_profile),
                ..Default::default()
            },
            None,
            None,
        );
        drop(_scoped);
        let _scoped2 = crate::server::direct::scope_selection(&prof_sel);
        let mg_req = json::parse_json(&format!(
            r#"{{"action":"register","id":"mg-bad-prof","path":"{}","draft":"","context":8192,"parallel":1}}"#,
            mg_dir.display()
        ))
        .unwrap();
        let out2 = Arc::new(Mutex::new(Vec::new()));
        let mut conn2 = crate::server::conn::Conn::memory(Arc::clone(&out2));
        let ok_lanes = || Ok(());
        crate::server::registry::handle_in(&e.h.state, &req, true, &mut conn2, "register", &mg_req, &reg, &ok_lanes);
        let reply2 = String::from_utf8(out2.lock().unwrap().clone()).unwrap();
        assert!(reply2.starts_with("HTTP/1.1 400"), "{reply2}");
        assert!(
            reply2.contains("wrong worker length"),
            "expected staged profile worker check, got: {reply2}"
        );
        assert!(!reg.join("pending").exists(), "failed profile preflight must not publish pending");

        // Case C: formats sent with a registration are validated and persisted by the handler, never dropped.
        let with_formats = json::parse_json(&format!(
            r#"{{"action":"register","id":"q3-new","path":"{}","draft":"","context":8192,"formats":{{"weights":"no such"}}}}"#,
            q3_dir.display()
        ))
        .unwrap();
        let out3 = Arc::new(Mutex::new(Vec::new()));
        let mut conn3 = crate::server::conn::Conn::memory(Arc::clone(&out3));
        crate::server::registry::handle_in(&e.h.state, &req, true, &mut conn3, "register", &with_formats, &reg, &ok_lanes);
        let reply3 = String::from_utf8(out3.lock().unwrap().clone()).unwrap();
        assert!(reply3.starts_with("HTTP/1.1 400") && reply3.contains("Unknown format"), "{reply3}");
        assert!(!reg.join("pending").exists());

        let valid_with_formats = json::parse_json(&format!(
            r#"{{"action":"register","id":"q3-new","path":"{}","draft":"","context":8192,"formats":{{"weights":"fp8","keys":"bf16","values":"bf16","drafter":"none","draft":null}}}}"#,
            q3_dir.display()
        ))
        .unwrap();
        let out4 = Arc::new(Mutex::new(Vec::new()));
        let mut conn4 = crate::server::conn::Conn::memory(Arc::clone(&out4));
        crate::server::registry::handle_in(&e.h.state, &req, true, &mut conn4, "register", &valid_with_formats, &reg, &ok_lanes);
        let reply4 = String::from_utf8(out4.lock().unwrap().clone()).unwrap();
        assert!(reply4.starts_with("HTTP/1.1 200") && reply4.contains(r#""restarting":true"#), "{reply4}");
        let pending = fs::read_to_string(reg.join("pending")).unwrap();
        assert_eq!(pending.lines().count(), 2, "pending must persist both model and formats: {pending}");
        let mut restored = e.h.state.cfg.clone();
        let mut restore_sel = sel.clone();
        assert_eq!(restore_from_with(&mut restored, &reg, Some(&mut restore_sel)), Ok(true));
        let own = &restored.per_model.iter().find(|(k, _)| k == "q3-new").unwrap().1;
        assert_eq!(own.precision, Some(crate::engine::fp8_graph::WeightPrecision::Fp8All));
        assert_eq!(own.kv_fp8_values, Some(false));
    }

    /// The shared management registration handler (`registry::handle_in`) enforces Qwen4
    /// reader/schedule controls with CLI-over-registration lane precedence before invoking
    /// the lane preflight callback, publishing `pending`/`chosen`, or mutating scoped policy.
    #[test]
    fn management_handler_enforces_q4_controls_before_preflight_and_pending() {
        let (root, reg, _q3_dir, _mg_dir, _q3_h6, common_h6, _) = direct_site("handler-q4-opts");
        let q4_dir = root.0.join("models/q4");
        let q4_fp8_dir = root.0.join("models/q4-fp8-first");
        crate::engine::qwen4::direct::fp8_request(&q4_fp8_dir);
        let _ = fs::remove_file(q4_fp8_dir.join("act.txt"));
        fs::copy(q4_dir.join("tokenizer.json"), q4_fp8_dir.join("tokenizer.json")).unwrap();
        fs::copy(q4_dir.join("model.safetensors"), q4_fp8_dir.join("model.safetensors")).unwrap();
        let mut e = build_embed_harness(&[("q4-one", false, None)], 65_536, 64, 1, Vec::new(), None);
        {
            let state = Arc::get_mut(&mut e.h.state).unwrap();
            state.cfg.mock_engine = None;
            state.cfg.kernels_dir = PathBuf::new();
            state.cfg.vision = false;
            state.cfg.max_ctx = 65_536;
            state.cfg.models = vec![ModelSpecEntry { id: "q4-one".into(), dir: q4_dir.clone() }];
            state.cfg.per_model = vec![
                (
                    "q4-one".into(),
                    ModelRunOptions { max_ctx: Some(4096), parallel: Some(1), ..Default::default() },
                ),
                (
                    "q4-cli-batch".into(),
                    ModelRunOptions { parallel: Some(2), ..Default::default() },
                ),
                (
                    "q4-cli-single".into(),
                    ModelRunOptions { parallel: Some(1), ..Default::default() },
                ),
                (
                    "q4-fp8-batch".into(),
                    ModelRunOptions {
                        precision: Some(crate::engine::fp8_graph::WeightPrecision::Fp8),
                        ..Default::default()
                    },
                ),
            ];
            state.comparison = Some(crate::server::direct::Comparison::Aliases(BTreeMap::from([(
                "q4-one".into(),
                crate::server::direct::Route::Qwen4 {
                    h6: common_h6.clone(),
                    profile: None,
                    bytes: 1,
                },
            )])));
        }
        let req = crate::server::http_io::HttpRequest {
            method: "POST".into(),
            target: "/v1/chat/completions/control".into(),
            path: "/v1/chat/completions/control".into(),
            query: HashMap::new(),
            headers: HashMap::from([
                ("content-type".into(), "application/json".into()),
                ("sec-fetch-site".into(), "same-origin".into()),
            ]),
            body: Vec::new(),
            streamed: None,
        };
        let ids = ["q4-one".to_string()];
        let owners = [
            None,
            Some(DirectAliases { ids: &ids, h6: common_h6, profile: None }),
            None, None, None, None,
        ];
        let sel_token = Selection::from_owners(
            &owners,
            DirectDefaults::default(),
            Some("reports"),
            Some("token"),
        );

        let preflight_calls = std::cell::Cell::new(0usize);
        let counting_preflight = || -> Result<(), String> {
            preflight_calls.set(preflight_calls.get() + 1);
            Ok(())
        };

        // 1. Multi-lane registration (JSON `parallel: 2`, CLI `--parallel q4-cli-batch=2`
        // overriding JSON `parallel: 1`, and first-load FP8 2-lane) fails closed under explicit
        // reports+token before invoking the lane preflight callback, publishing pending/chosen,
        // or leaking `several_models`.
        let _scoped = crate::server::direct::scope_selection(&sel_token);
        crate::nic::options::planned_apart(|| {
            crate::nic::options::set_several_models(false);
            let notes_before = crate::nic::options::load_notes();
            for (id, dir, json_par) in [
                ("q4-batch", &q4_dir, 2),
                ("q4-cli-batch", &q4_dir, 1),
                ("q4-fp8-batch", &q4_fp8_dir, 2),
            ] {
                let body = json::parse_json(&format!(
                    r#"{{"action":"register","id":"{id}","path":"{}","draft":"","context":8192,"parallel":{json_par}}}"#,
                    dir.display()
                ))
                .unwrap();
                let out = Arc::new(Mutex::new(Vec::new()));
                let mut conn = crate::server::conn::Conn::memory(Arc::clone(&out));
                crate::server::registry::handle_in(
                    &e.h.state, &req, true, &mut conn, "register", &body, &reg, &counting_preflight,
                );
                let reply = String::from_utf8(out.lock().unwrap().clone()).unwrap();
                assert!(reply.starts_with("HTTP/1.1 400"), "{id}: {reply}");
                assert!(
                    reply.contains(&format!("Direct alias {id}")) && reply.contains("Qwen4 Direct batch"),
                    "{id}: {reply}"
                );
                assert_eq!(preflight_calls.get(), 0, "{id} must reject before preflight callback");
                assert!(!reg.join("pending").exists() && !reg.join("chosen").exists());
                assert!(!crate::nic::options::several_models());
                assert_eq!(crate::nic::options::load_notes(), notes_before);
            }
        });

        // 2. CLI `--parallel q4-cli-single=1` overriding JSON `parallel: 2` passes Qwen4 reader/schedule
        // validation as 1-lane (reaching kernel-object planning rather than a batch refusal) with
        // zero lane-preflight invocations.
        let cli_single_body = json::parse_json(&format!(
            r#"{{"action":"register","id":"q4-cli-single","path":"{}","draft":"","context":4096,"parallel":2}}"#,
            q4_dir.display()
        ))
        .unwrap();
        let out_single = Arc::new(Mutex::new(Vec::new()));
        let mut conn_single = crate::server::conn::Conn::memory(Arc::clone(&out_single));
        crate::server::registry::handle_in(
            &e.h.state, &req, true, &mut conn_single, "register", &cli_single_body, &reg, &counting_preflight,
        );
        let reply_single = String::from_utf8(out_single.lock().unwrap().clone()).unwrap();
        assert!(
            reply_single.starts_with("HTTP/1.1 200") || reply_single.contains("direct_embedp_gaudi2.o"),
            "CLI --parallel=1 override should pass reader/schedule validation: {reply_single}"
        );
        assert_eq!(preflight_calls.get(), 0, "1-lane Qwen4 must not invoke multi-lane firmware preflight");
        let _ = fs::remove_file(reg.join("pending"));
        let _ = fs::remove_file(reg.join("chosen"));

        // 3. Bogus or diagnostic server selection fails before preflight or publishing pending.
        drop(_scoped);
        for (reader, schedule, needle) in [
            (None, Some("bogus"), "--q4-direct-plan needs"),
            (Some("reports"), Some("windowed"), "(1-lane)"),
        ] {
            let bad_sel = Selection::from_owners(&owners, DirectDefaults::default(), reader, schedule);
            let _bad = crate::server::direct::scope_selection(&bad_sel);
            let body = json::parse_json(&format!(
                r#"{{"action":"register","id":"q4-bad","path":"{}","draft":"","context":4096,"parallel":1}}"#,
                q4_dir.display()
            ))
            .unwrap();
            let out = Arc::new(Mutex::new(Vec::new()));
            let mut conn = crate::server::conn::Conn::memory(Arc::clone(&out));
            crate::server::registry::handle_in(
                &e.h.state, &req, true, &mut conn, "register", &body, &reg, &counting_preflight,
            );
            let reply = String::from_utf8(out.lock().unwrap().clone()).unwrap();
            assert!(reply.starts_with("HTTP/1.1 400") && reply.contains(needle), "{reply}");
            assert_eq!(preflight_calls.get(), 0);
            assert!(!reg.join("pending").exists() && !reg.join("chosen").exists());
        }
    }

    /// Saved context overrides must not make `--ghost-drafts` admission order-dependent when
    /// another accepted alias fails Phase 2 and is removed, shrinking the server to one model.
    #[test]
    fn saved_context_overrides_do_not_make_ghost_draft_admission_order_dependent() {
        use crate::server::registry::{publish, restore_from_with};

        let (root, reg, _q3_dir, _mg_dir, _q3_h6, common_h6, mut cfg) = direct_site("ctx-order");
        let nano_dir = root.0.join("models/nano");
        write_nano_checkpoint(&nano_dir);

        // Break MuseGlimmer geometry so its saved context and fallback both fail in Phase 2.
        let stale_mg = root.0.join("models/stale-mg");
        let orig_mg_cfg = crate::engine::muse_glimmer::tests::glimmer_15_config();
        let bad_mg_cfg = orig_mg_cfg.replace(
            r#""intermediate_size": 19968"#,
            r#""intermediate_size": 16384"#,
        );
        assert_ne!(bad_mg_cfg, orig_mg_cfg);
        write_checkpoint(&stale_mg, &bad_mg_cfg);

        cfg.models.clear();
        cfg.max_ctx = 65_536;
        cfg.ghost_drafts = true;
        cfg.per_model = vec![(
            "nano".into(),
            ModelRunOptions {
                cards: Some("01:00.0".into()),
                ..Default::default()
            },
        )];
        let empty_owners: [Option<DirectAliases<'_>>; 6] = Default::default();
        let defaults = DirectDefaults {
            h6: Some(common_h6),
            nemochonk_transport: Some(
                crate::engine::nemochonk::cards::transport::TransportConfig::default(),
            ),
            ..Default::default()
        };

        let nano_add = add_line("nano", &nano_dir, 4096);
        let stale_add = add_line("stale-mg", &stale_mg, 4096);
        let nano_ctx = r#"{"id":"nano","context":8192}"#;
        let stale_ctx = r#"{"id":"stale-mg","context":8192}"#;

        for (label, content) in [
            (
                "nano-ctx-first",
                format!("{nano_add}\n{stale_add}\n{nano_ctx}\n{stale_ctx}\n"),
            ),
            (
                "stale-ctx-first",
                format!("{nano_add}\n{stale_add}\n{stale_ctx}\n{nano_ctx}\n"),
            ),
        ] {
            publish(&reg, "active", &content).unwrap();
            let mut sel = Selection::from_owners(&empty_owners, defaults.clone(), None, None);
            let mut restored = cfg.clone();
            assert_eq!(
                restore_from_with(&mut restored, &reg, Some(&mut sel)),
                Ok(false),
                "{label}"
            );
            assert!(
                restored.models.is_empty(),
                "{label}: singleton-refused nano must not escape restore: {:?}",
                ids_of(&restored)
            );
            assert!(sel.owner_for("nano").is_none(), "{label}");
            assert!(sel.owner_for("stale-mg").is_none(), "{label}");
        }
    }

    /// A kept DFusion head (`Origin::Kept`) pointing at an accepted alias whose checkpoint
    /// changed to a non-DFusion family (Gemma 4) must not drop the healthy alias, while a new
    /// incompatible head (`Origin::New`) in `pending` must still fail the trial.
    #[test]
    fn kept_dfusion_head_does_not_drop_healthy_gemma_alias_while_new_head_refuses_trial() {
        use crate::server::registry::{publish, restore_from_with};

        let (root, reg, _q3_dir, _mg_dir, _q3_h6, common_h6, mut cfg) = direct_site("kept-head");
        let gemma_dir = root.0.join("models/gemma");
        let gemma_cfg = crate::engine::gemma4::tests::b31_config()
            .replacen(r#""vocab_size""#, r#""max_position_embeddings": 262144, "vocab_size""#, 1);
        write_checkpoint(&gemma_dir, &gemma_cfg);
        let head_file = root.0.join("heads/keep.dfusion");
        fs::create_dir_all(head_file.parent().unwrap()).unwrap();
        fs::write(&head_file, b"head").unwrap();

        cfg.models.clear();
        cfg.per_model.clear();
        cfg.max_ctx = 65_536;
        let mut df_args = crate::dfusion::Arguments::default();
        df_args
            .set("--dfusion-file", head_file.to_str().unwrap().into())
            .unwrap();
        let mut df_opts = df_args.finish().unwrap().unwrap();
        df_opts.origin = crate::dfusion::Origin::Kept;
        cfg.dfusion = Some(df_opts);
        let empty_owners: [Option<DirectAliases<'_>>; 6] = Default::default();
        let defaults = DirectDefaults {
            h6: Some(common_h6),
            ..Default::default()
        };

        let gemma_add = add_line("gemma", &gemma_dir, 4096);
        let head_line = r#"{"head":"keep.dfusion","id":"gemma"}"#;

        // 1. Both registration and head are accepted (`active` -> `Origin::Kept`): healthy Gemma 4
        // alias survives Phase 1 admission so managed startup's `fusion::settle` can leave the head out.
        publish(&reg, "active", &format!("{gemma_add}\n{head_line}\n")).unwrap();
        let mut sel = Selection::from_owners(&empty_owners, defaults.clone(), None, None);
        let mut restored = cfg.clone();
        assert_eq!(restore_from_with(&mut restored, &reg, Some(&mut sel)), Ok(false));
        assert_eq!(ids_of(&restored), ["gemma"]);
        assert!(sel.owner_for("gemma").is_some());

        // 2. A newly chosen incompatible head (`pending` -> `Origin::New`) still rejects the trial.
        publish(&reg, "active", &format!("{gemma_add}\n")).unwrap();
        publish(&reg, "pending", &format!("{gemma_add}\n{head_line}\n")).unwrap();
        let mut trial_sel = Selection::from_owners(&empty_owners, defaults, None, None);
        let err = restore_from_with(&mut cfg.clone(), &reg, Some(&mut trial_sel)).unwrap_err();
        assert!(err.contains("Direct alias gemma"), "{err}");
    }

    /// On a multi-card host without `GAUDIUM_CARD_CONTROL`:
    /// 1. Empty or skipped registries never probe card capacity prematurely.
    /// 2. Wrong options (invalid context, 2-card embedding, bad card list) are reported first.
    /// 3. Valid plans still fail closed with the ambiguous multi-card error in restore, live
    ///    registration, and Phase 2 load checks.
    #[test]
    fn multi_card_ambiguous_control_reports_option_errors_first_and_rejects_valid_plans() {
        use crate::server::registry::{add_with_capacity, publish, restore_from_with_capacity};
        use std::sync::atomic::{AtomicUsize, Ordering};

        let (root, reg, q3_dir, _mg_dir, _q3_h6, common_h6, mut base) = direct_site("multi-ctrl");
        let q4_dir = root.0.join("models/q4");
        let emb_dir = root.0.join("models/q3-emb");
        let emb_cfg = QWEN3_CFG
            .replace("Qwen3ForCausalLM", "Qwen3VLForEmbedding")
            .replace(r#""model_type": "qwen3""#, r#""model_type": "qwen3vl""#);
        assert_ne!(emb_cfg, QWEN3_CFG);
        write_checkpoint(&emb_dir, &emb_cfg);

        let ambiguous = "this machine has 8 cards: name the control node in GAUDIUM_CARD_CONTROL";
        let probes = AtomicUsize::new(0);
        let err_cap = |_cfg: &ServerConfig, _id: &str| -> Result<Option<u64>, String> {
            probes.fetch_add(1, Ordering::Relaxed);
            Err(ambiguous.into())
        };

        let empty_owners: [Option<DirectAliases<'_>>; 6] = Default::default();
        base.models.clear();
        base.per_model.clear();
        base.max_ctx = 65_536;

        // 1. Accepted entry skipped in Stage 1A (no H6) leaves no plain entries to admit,
        // so restore must not probe card capacity and must succeed with empty models.
        let valid_line = format!(
            r#"{{"id":"reg-q3","path":"{}","draft":"","context":4096}}"#,
            q3_dir.display()
        );
        publish(&reg, "active", &format!("{valid_line}\n")).unwrap();
        let mut skipped_cfg = base.clone();
        let mut skipped_sel =
            Selection::from_owners(&empty_owners, DirectDefaults::default(), None, None);
        assert_eq!(
            restore_from_with_capacity(&mut skipped_cfg, &reg, Some(&mut skipped_sel), &err_cap),
            Ok(false)
        );
        assert!(skipped_cfg.models.is_empty());
        assert_eq!(probes.load(Ordering::Relaxed), 0, "skipped registry must not probe capacity");

        // 2. Wrong context (2048) in pending trial is reported BEFORE ambiguous card control.
        let defaults = DirectDefaults {
            h6: Some(common_h6.clone()),
            ..Default::default()
        };
        let bad_ctx_line = format!(
            r#"{{"id":"reg-q3","path":"{}","draft":"","context":2048}}"#,
            q3_dir.display()
        );
        publish(&reg, "active", "").unwrap();
        publish(&reg, "pending", &format!("{bad_ctx_line}\n")).unwrap();
        let mut sel = Selection::from_owners(&empty_owners, defaults.clone(), None, None);
        let err = restore_from_with_capacity(&mut base.clone(), &reg, Some(&mut sel), &err_cap)
            .unwrap_err();
        assert!(err.contains("multiple of 4096"), "{err}");

        // 3. Embedding alias under a two-card default is reported BEFORE ambiguous card control.
        let emb_line = format!(
            r#"{{"id":"emb-reg","path":"{}","draft":"","context":4096}}"#,
            emb_dir.display()
        );
        let two_card_defaults = DirectDefaults {
            h6: Some(common_h6.clone()),
            cards: Some("01:00.0,02:00.0".into()),
            ..Default::default()
        };
        publish(&reg, "pending", &format!("{emb_line}\n")).unwrap();
        let mut emb_sel = Selection::from_owners(&empty_owners, two_card_defaults.clone(), None, None);
        let err = restore_from_with_capacity(&mut base.clone(), &reg, Some(&mut emb_sel), &err_cap)
            .unwrap_err();
        assert!(
            err.contains("emb-reg")
                && (err.contains("an embedding model runs on one card, not on the 2 of --cards")
                    || err.contains("GAUDIUM_CARD_LAUNCH")),
            "{err}"
        );

        // 4. Valid pending trial STILL fails closed on ambiguous card control.
        publish(&reg, "pending", &format!("{valid_line}\n")).unwrap();
        let mut valid_sel = Selection::from_owners(&empty_owners, defaults.clone(), None, None);
        let err = restore_from_with_capacity(&mut base.clone(), &reg, Some(&mut valid_sel), &err_cap)
            .unwrap_err();
        assert!(err.contains(ambiguous), "{err}");

        // 4b. An accepted entry is no worse for it: the start fails, and neither the alias nor its saved
        // context is skipped. The next start with a readable card has both.
        let saved_ctx = r#"{"context":8192,"id":"reg-q3"}"#;
        for lines in [valid_line.clone(), format!("{valid_line}\n{saved_ctx}")] {
            publish(&reg, "active", &format!("{lines}\n")).unwrap();
            let mut kept = base.clone();
            let mut kept_sel = Selection::from_owners(&empty_owners, defaults.clone(), None, None);
            let err = restore_from_with_capacity(&mut kept, &reg, Some(&mut kept_sel), &err_cap).unwrap_err();
            assert!(err.contains("Direct alias reg-q3: ") && err.contains(ambiguous), "{err}");
            assert!(kept.models.is_empty() && kept_sel.owner_for("reg-q3").is_none());
            assert_eq!(restore_from_with(&mut kept, &reg, Some(&mut kept_sel)), Ok(false));
            assert_eq!(ids_of(&kept), ["reg-q3"]);
        }

        // 5. Live registration (`add_with_capacity`): wrong option first, valid plan still rejects.
        let emb_req = json::parse_json(&emb_line).unwrap();
        let mut reg_sel = Selection::from_owners(&empty_owners, two_card_defaults, None, None);
        let err = add_with_capacity(
            &mut base.clone(),
            &reg,
            &emb_req,
            Some(&mut reg_sel),
            true,
            &err_cap,
        )
        .unwrap_err();
        assert!(
            err.contains("emb-reg")
                && (err.contains("an embedding model runs on one card, not on the 2 of --cards")
                    || err.contains("GAUDIUM_CARD_LAUNCH")),
            "{err}"
        );

        let valid_req = json::parse_json(&valid_line).unwrap();
        let mut ok_reg_sel = Selection::from_owners(&empty_owners, defaults.clone(), None, None);
        let err = add_with_capacity(
            &mut base.clone(),
            &reg,
            &valid_req,
            Some(&mut ok_reg_sel),
            true,
            &err_cap,
        )
        .unwrap_err();
        assert!(err.contains(ambiguous), "{err}");

        // 6. Phase 2 `context::check_with`: wrong option first, valid load still rejects.
        let mut phase2_cfg = base.clone();
        phase2_cfg.models.push(ModelSpecEntry {
            id: "reg-q3".into(),
            dir: q3_dir.clone(),
        });
        phase2_cfg.per_model.push((
            "reg-q3".into(),
            ModelRunOptions {
                max_ctx: Some(2048),
                parallel: Some(1),
                ..Default::default()
            },
        ));
        let mut p2_sel = Selection::from_owners(&empty_owners, defaults.clone(), None, None);
        p2_sel.bind_added(&mut phase2_cfg, "reg-q3", &q3_dir).unwrap();
        let _scoped = crate::server::direct::scope_selection(&p2_sel);
        let bad_p2 = crate::server::context::check_with(&phase2_cfg, "reg-q3", Err(ambiguous.into()))
            .unwrap_err();
        assert!(bad_p2.contains("multiple of 4096"), "{bad_p2}");
        phase2_cfg.per_model[0].1.max_ctx = Some(4096);
        let ok_p2 = crate::server::context::check_with(&phase2_cfg, "reg-q3", Err(ambiguous.into()))
            .unwrap_err();
        assert!(ok_p2.contains(ambiguous), "{ok_p2}");
        drop(_scoped);

        // 7. Qwen4 preflight runs BEFORE ambiguous card-control HBM probing in restore, live
        // registration, and Phase 2 checks, while valid multi-lane Qwen4 still fails closed on it.
        let q4_batch_line = format!(
            r#"{{"id":"reg-q4-batch","path":"{}","draft":"","context":8192,"parallel":2}}"#,
            q4_dir.display()
        );
        let q4_batch_req = json::parse_json(&q4_batch_line).unwrap();
        let mut q4_base = base.clone();
        q4_base.vision = false;
        q4_base.kernels_dir = PathBuf::new();

        // Pending & live 2-lane Qwen4 under explicit reports+token fail in bind_added with 0 probes.
        let probes_before = probes.load(Ordering::Relaxed);
        publish(&reg, "active", "").unwrap();
        publish(&reg, "pending", &format!("{q4_batch_line}\n")).unwrap();
        let mut q4_tok_sel =
            Selection::from_owners(&empty_owners, defaults.clone(), Some("reports"), Some("token"));
        let err = restore_from_with_capacity(&mut q4_base.clone(), &reg, Some(&mut q4_tok_sel), &err_cap)
            .unwrap_err();
        assert!(err.contains("Direct alias reg-q4-batch") && err.contains("Qwen4 Direct batch"), "{err}");
        let mut q4_live_tok_sel =
            Selection::from_owners(&empty_owners, defaults.clone(), Some("reports"), Some("token"));
        let err = add_with_capacity(
            &mut q4_base.clone(),
            &reg,
            &q4_batch_req,
            Some(&mut q4_live_tok_sel),
            true,
            &err_cap,
        )
        .unwrap_err();
        assert!(err.contains("Direct alias reg-q4-batch") && err.contains("Qwen4 Direct batch"), "{err}");
        // Accepted active 2-lane Qwen4 skipped under reports+token also performs 0 HBM probes.
        publish(&reg, "active", &format!("{q4_batch_line}\n")).unwrap();
        let mut q4_skip_cfg = q4_base.clone();
        let mut q4_skip_sel =
            Selection::from_owners(&empty_owners, defaults.clone(), Some("reports"), Some("token"));
        assert_eq!(
            restore_from_with_capacity(&mut q4_skip_cfg, &reg, Some(&mut q4_skip_sel), &err_cap),
            Ok(false)
        );
        assert!(q4_skip_cfg.models.is_empty());
        assert_eq!(
            probes.load(Ordering::Relaxed),
            probes_before,
            "rejected/skipped Qwen4 reader/schedule must never probe card capacity"
        );

        // Valid selector-free 2-lane Qwen4 pending & live registrations still fail closed on ambiguous HBM.
        publish(&reg, "active", "").unwrap();
        publish(&reg, "pending", &format!("{q4_batch_line}\n")).unwrap();
        let mut q4_ok_sel = Selection::from_owners(&empty_owners, defaults.clone(), None, None);
        let err = restore_from_with_capacity(&mut q4_base.clone(), &reg, Some(&mut q4_ok_sel), &err_cap)
            .unwrap_err();
        assert!(err.contains(ambiguous), "{err}");
        let mut q4_live_ok_sel = Selection::from_owners(&empty_owners, defaults, None, None);
        let err = add_with_capacity(
            &mut q4_base.clone(),
            &reg,
            &q4_batch_req,
            Some(&mut q4_live_ok_sel),
            true,
            &err_cap,
        )
        .unwrap_err();
        assert!(err.contains(ambiguous), "{err}");

        // Phase 2 `context::check_with` reports bogus Qwen4 plan BEFORE ambiguous HBM.
        let mut q4_p2_cfg = q4_base;
        q4_p2_cfg.models.push(ModelSpecEntry {
            id: "q4-existing".into(),
            dir: q4_dir,
        });
        q4_p2_cfg.per_model.push((
            "q4-existing".into(),
            ModelRunOptions {
                max_ctx: Some(8192),
                parallel: Some(2),
                ..Default::default()
            },
        ));
        let q4_ids = ["q4-existing".to_string()];
        let q4_owners = [
            None,
            Some(DirectAliases { ids: &q4_ids, h6: common_h6, profile: None }),
            None, None, None, None,
        ];
        let q4_bad_p2_sel = Selection::from_owners(&q4_owners, DirectDefaults::default(), None, Some("bogus"));
        let _scoped_q4 = crate::server::direct::scope_selection(&q4_bad_p2_sel);
        let err = crate::server::context::check_with(&q4_p2_cfg, "q4-existing", Err(ambiguous.into()))
            .unwrap_err();
        assert!(err.contains("--q4-direct-plan needs"), "{err}");
    }

    /// Non-`GAUDIUM_*` marker for isolated child re-execution in host tests.
    const ALONE_KEY: &str = "TEST_REGISTRY_ALONE";

    /// Whatever number of slots and place for the images is chosen, the model stays in the formats it was started with,
    /// also those that nobody named (#1203).
    #[test]
    fn no_choice_of_slots_or_images_moves_a_format() {
        use crate::engine::direct_hbm::{with_test_probes, TestFixture, TEST_CARD_BYTES};
        use crate::server::{direct, formats, room};
        if alone_with(&[(ALONE_KEY, "room-formats")]).is_some() {
            return;
        }
        let (root, _, q3_dir, mg_dir, h6, common_h6, mut cfg) = direct_site("room-formats");
        let nano_dir = root.0.join("models/nano");
        write_nano_checkpoint(&nano_dir);
        let at = |id: &str, dir: &Path| ModelSpecEntry { id: id.into(), dir: dir.into() };
        cfg.models = vec![at("q3", &q3_dir), at("glim", &mg_dir), at("nano", &nano_dir), at("nano-drafts", &nano_dir), at("nano-4", &nano_dir)];
        let own = |cards: Option<&str>| ModelRunOptions { max_ctx: Some(65_536), parallel: Some(1), cards: cards.map(Into::into), ..Default::default() };
        cfg.per_model = vec![
            ("q3".into(), own(None)), ("glim".into(), own(None)), ("nano".into(), own(Some("01:00.0"))),
            ("nano-drafts".into(), ModelRunOptions { own_mtp: true, ..own(Some("01:00.0")) }),
            ("nano-4".into(), own(Some("01:00.0,02:00.0,03:00.0,04:00.0"))),
        ];
        let ids: [Vec<String>; 3] = [&["q3"][..], &["glim"], &["nano", "nano-drafts", "nano-4"]].map(|l| l.iter().map(|s| s.to_string()).collect());
        let of = |i: usize, h6: &PathBuf| Some(DirectAliases { ids: &ids[i], h6: h6.clone(), profile: None });
        let sel = Selection::from_owners(&[of(0, &h6), None, of(1, &common_h6), None, None, of(2, &common_h6)], DirectDefaults::default(), None, None);
        let _scoped = direct::scope_selection(&sel);
        for (id, _) in &cfg.per_model {
            let loads = |more: String| {
                let next = room::on_screen(&cfg, id, &json::parse_json(&more).unwrap()).unwrap();
                // (the load as it is planned: the plan of several cards or slots could choose what its options leave open)
                let cards = [1, 2, 3, 4].map(|n| (["01:00.0", "02:00.0", "03:00.0", "04:00.0"][n - 1], n as u32 - 1, Some(TEST_CARD_BYTES)));
                with_test_probes(TestFixture::from_cards(&cards, Ok(Some("/dev/accel/accel_controlD0".into()))), || {
                    formats::loaded_as(&next, id, None).map(|a| formats::json_of(&a.choice)).map_err(|e| e.text().to_string())
                })
            };
            let start = loads("{}".into()).unwrap();
            // (each number of slots, each place for the images beside one and two, and kept prompt positions)
            for slots in [1, 2, 3, 4, 8] {
                for images in ["null", r#""on""#, r#""host""#, r#""off""#].into_iter().take(if slots <= 2 { 4 } else { 1 }) {
                    match loads(format!(r#"{{"slots":{slots},"images":{images}}}"#)) {
                        Ok(now) => assert_eq!(now, start, "{id}, {slots} slots, images {images}"),
                        // (a load that is refused moves nothing, but the slots alone are refused by the memory only)
                        Err(why) => assert_ne!(images, "null", "{id}, {slots} slots: {why}"),
                    }
                }
            }
            for kept in ["null", r#""auto""#, r#""off""#, "1"] {
                assert_eq!(loads(format!(r#"{{"kept":{kept}}}"#)).unwrap(), start, "{id}, kept {kept}");
            }
            for drafts in ["null", r#""auto""#, r#""off""#, "1", r#""max:2""#] {
                assert_eq!(loads(format!(r#"{{"drafts":{drafts}}}"#)).unwrap(), start, "{id}, drafts {drafts}");
            }
        }
    }

    /// Slots and images are chosen beside the context, in the same record. What is asked for is loaded or refused, no
    /// format changes with it, and `null` gives back what the server was started with.
    #[test]
    fn the_model_screen_changes_slots_and_images_and_never_a_format() {
        use crate::engine::direct_hbm::{with_test_probes, TestFixture, SCAL_OVERHEAD, TEST_CARD_BYTES};
        use crate::server::{direct, room};
        if alone_with(&[(ALONE_KEY, "room")]).is_some() {
            return;
        }
        let (_root, reg, _, mg_dir, _, common_h6, _) = direct_site("room");
        let mut e = build_embed_harness(&[("glim", false, None)], 65_536, 64, 1, Vec::new(), None);
        {
            let state = Arc::get_mut(&mut e.h.state).unwrap();
            (state.cfg.mock_engine, state.cfg.vision, state.cfg.max_ctx) = (None, false, 65_536);
            state.cfg.models = vec![ModelSpecEntry { id: "glim".into(), dir: mg_dir.clone() }];
            let own = ModelRunOptions { max_ctx: Some(65_536), parallel: Some(1), precision: Some(crate::engine::fp8_graph::WeightPrecision::Bf16), ..Default::default() };
            state.cfg.per_model = vec![("glim".into(), own)];
            state.models[0].dir = mg_dir;
        }
        let ids = ["glim".to_string()];
        let owners = [None, None, Some(DirectAliases { ids: &ids, h6: common_h6, profile: None }), None, None, None];
        let sel = Selection::from_owners(&owners, DirectDefaults::default(), None, None);
        let _scoped = direct::scope_selection(&sel);
        let req = crate::server::http_io::HttpRequest {
            method: "POST".into(),
            target: "/gaudium/engine".into(),
            path: "/gaudium/engine".into(),
            query: HashMap::new(),
            headers: [("content-type", "application/json"), ("sec-fetch-site", "same-origin")].map(|(k, v)| (k.into(), v.into())).into(),
            body: Vec::new(),
            streamed: None,
        };
        let ask = |card: u64, action: &str, more: &str| {
            // (each question goes to a server that has started again after the last change)
            crate::signals::term_flag().store(false, std::sync::atomic::Ordering::Release);
            let body = json::parse_json(&format!(r#"{{"action":"{action}","id":"glim"{more}}}"#)).unwrap();
            let out = Arc::new(Mutex::new(Vec::new()));
            let mut conn = crate::server::conn::Conn::memory(Arc::clone(&out));
            let cards = TestFixture::from_cards(&[("01:00.0", 0, Some(card))], Ok(Some("/dev/accel/accel_controlD0".into())));
            with_test_probes(cards, || crate::server::registry::handle_in(&e.h.state, &req, true, &mut conn, action, &body, &reg, &|| Ok(())));
            let text = String::from_utf8(out.lock().unwrap().clone()).unwrap();
            let (head, body) = text.split_once("\r\n\r\n").unwrap();
            (head.starts_with("HTTP/1.1 200"), body.to_string())
        };
        let limits = |card, more: &str| {
            let (ok, body) = ask(card, "load_options", more);
            assert!(ok, "{body}");
            json::parse_json(&body).unwrap()
        };
        let n = |v: &JsonValue, k: &str| v.get("slots").unwrap().get(k).unwrap().as_u64();
        let v = limits(TEST_CARD_BYTES, "");
        assert_eq!((n(&v, "value"), n(&v, "start"), n(&v, "most")), (None, Some(1), Some(16)), "{}", v.dump());
        let fits = n(&v, "fits").unwrap();
        assert!(fits >= 4, "{}", v.dump());
        let vision = v.get("vision").unwrap();
        assert_eq!((vision.get("value").unwrap().as_str(), vision.get("start").unwrap().as_str()), (None, Some("off")), "{}", v.dump());
        assert_eq!(n(&limits(TEST_CARD_BYTES, r#","slots":4"#), "value"), Some(4));

        // a wrong choice is refused and leaves nothing to start with
        for wrong in [r#""slots":0"#, r#""slots":17"#, r#""slots":9007199254740991"#, r#""slots":"many""#, r#""images":"maybe""#, r#""images":true"#] {
            let (ok, body) = ask(TEST_CARD_BYTES, "set_context", &format!(r#","context":65536,{wrong}"#));
            assert!(!ok && !reg.join("pending").exists(), "{wrong}: {body}");
        }
        // images asked for by name on a card with room for the text alone: the reason, not a load without them
        let bytes = |images: &str| {
            let v = json::parse_json(&format!(r#"{{"images":"{images}"}}"#)).unwrap();
            let mut cfg = room::on_screen(&e.h.state.cfg, "glim", &v).unwrap();
            with_test_probes(TestFixture::from_cards(&[("01:00.0", 0, Some(TEST_CARD_BYTES))], Ok(Some("/dev/accel/accel_controlD0".into()))), || {
                direct::plan(&mut cfg, "glim", Some(TEST_CARD_BYTES)).unwrap().map_err(|e| e.text().to_string()).unwrap().bytes
            })
        };
        let (text, all) = (bytes("off"), bytes("on"));
        assert!(text < all, "the images take room: {text} {all}");
        let small = text + SCAL_OVERHEAD;
        let (ok, why) = ask(small, "set_context", r#","context":65536,"images":"on""#);
        assert!(!ok && why.contains("GiB") && !reg.join("pending").exists(), "{why}");
        let v = limits(small, "");
        let options = v.get("vision").unwrap().get("options").unwrap().as_array().unwrap().to_vec();
        let refused: Vec<_> = options.iter().map(|o| (o.get("value").unwrap().as_str(), o.get("refused").unwrap().as_str().is_some())).collect();
        assert_eq!((refused[0], refused[1], refused[3]), ((None, false), (Some("on"), true), (Some("off"), false)), "{}", v.dump());

        // what is chosen is one line, and the next start has it
        let (ok, body) = ask(TEST_CARD_BYTES, "set_context", r#","context":65536,"slots":4,"images":"on""#);
        assert!(ok, "{body}");
        assert_eq!(fs::read_to_string(reg.join("pending")).unwrap(), "{\"context\":65536,\"slots\":4,\"images\":\"on\",\"id\":\"glim\"}\n");
        // the start takes the trial; then one step puts back what this change replaced, once, and nothing that came after it
        let text = |name: &str| fs::read_to_string(reg.join(name)).unwrap();
        let start_takes_it = || fs::rename(reg.join("pending"), reg.join("active")).unwrap();
        let model = r#"{"id":"other","path":"/models/other","draft":"","context":8192}"#;
        let trial = text("pending");
        let size = |ctx: u64| {
            let (ok, body) = ask(TEST_CARD_BYTES, "set_context", &format!(r#","context":{ctx},"change":"edit""#));
            assert!(ok, "{body}");
            let v = json::parse_json(&body).unwrap();
            let name = v.get("change").unwrap().as_str().unwrap();
            assert_ne!(name, "edit", "only the server names the change");
            name.to_string()
        };
        let undo = |name: &str| ask(TEST_CARD_BYTES, "undo", &format!(r#","change":"{name}""#));
        publish(&reg, "active", model).unwrap();
        let first = size(32_768);
        let (ok, why) = undo(&first);
        assert!(!ok && why.contains("in between"), "a change that no start has taken is not undone: {why}");
        start_takes_it();
        assert!(!ask(TEST_CARD_BYTES, "undo", "").0 && !undo("edit").0 && !undo("no name").0, "only by its name");
        assert!(undo(&first).0);
        assert_eq!(text("pending"), model);
        start_takes_it();
        assert!(!undo(&first).0, "once");
        // #1399: two requests with the same client name, including a return to a previous result.
        let a = size(32_768);
        start_takes_it();
        assert!(!undo(&first).0);
        let b = size(16_384);
        start_takes_it();
        assert_ne!(a, b);
        let second = text("active");
        assert!(!undo(&a).0 && !undo("edit").0 && !reg.join("pending").exists());
        assert!(undo(&b).0 && text("pending").contains("32768"));
        start_takes_it();
        let c = size(16_384);
        start_takes_it();
        assert_eq!(second, text("active"));
        assert!(!undo(&b).0, "a later change with the same result");
        // #1422: saving the identical settings is still a new edit and its undo works just once.
        let same = size(16_384);
        assert_eq!(second, text("pending"));
        assert!(!undo(&same).0, "the identical save has not been accepted yet");
        start_takes_it();
        assert!(!undo(&c).0 && !reg.join("pending").exists());
        assert!(undo(&same).0);
        start_takes_it();
        assert_eq!(second, text("active"));
        assert!(!undo(&same).0 && !reg.join("pending").exists(), "an identical restore consumes the record");
        let last = size(16_384);
        start_takes_it();
        let added = format!("{}{{\"context\":8192,\"id\":\"other\"}}\n", text("active"));
        publish(&reg, "active", &added).unwrap();
        assert!(!undo(&last).0, "another model was changed since");
        assert_eq!(text("active"), added);
        // a change without a name gets one, which the answer tells
        let (_, body) = ask(TEST_CARD_BYTES, "set_context", r#","context":32768"#);
        start_takes_it();
        let name = json::parse_json(&body).unwrap().get("change").unwrap().as_str().unwrap().to_string();
        assert!(undo(&name).0);
        assert_eq!(text("pending"), added);
        publish(&reg, "active", "").unwrap();
        publish(&reg, "pending", &trial).unwrap();

        let was = e.h.state.cfg.clone();
        let mut now = was.clone();
        assert_eq!(restore_from_with(&mut now, &reg, Some(&mut sel.clone())), Ok(true));
        let own = |cfg: &ServerConfig| {
            let o = &cfg.per_model[0].1;
            (o.max_ctx, o.parallel, o.vision_patches, o.vision_device, o.precision, o.kv_fp8_values, o.draft_model.clone())
        };
        let (before, after) = (own(&was), own(&now));
        assert_eq!((after.0, after.1, after.2, after.3), (Some(65_536), Some(4), None, Some(crate::decisions::VisDevice::VisCard)));
        assert_eq!((after.4, after.5, &after.6), (before.4, before.5, &before.6), "no format changes");
        // a request that names neither keeps both, and `null` goes back to the start
        let of = |more: &str| own(&room::on_screen(&now, "glim", &json::parse_json(more).unwrap()).unwrap());
        assert_eq!(of("{}"), after);
        assert_eq!(of(r#"{"slots":null,"images":null}"#), (after.0, before.1, before.2, before.3, before.4, before.5, before.6.clone()));
        assert_eq!(of(r#"{"slots":2}"#).1, Some(2));
        // the largest image that the start names for the model stays, wherever images are read, also after off
        let mut capped = was.clone();
        capped.per_model[0].1.vision_patches = Some(1024);
        for (more, want) in [(r#"{"images":"on"}"#, Some(1024)), (r#"{"images":"host"}"#, Some(1024)), (r#"{"images":"off"}"#, Some(0)), (r#"{"images":null}"#, Some(1024))] {
            let off = room::on_screen(&capped, "glim", &json::parse_json(r#"{"images":"off"}"#).unwrap()).unwrap();
            for from in [&capped, &off] {
                assert_eq!(room::on_screen(from, "glim", &json::parse_json(more).unwrap()).unwrap().per_model[0].1.vision_patches, want, "{more}");
            }
        }
        // a start that had to leave its images out plans them anew when a choice is taken back
        let mut left = was.clone();
        let o = &mut left.per_model[0].1;
        (o.vision_patches, o.images_by_default, o.images_left_out) = (Some(0), true, Some("no room".into()));
        let pick = |cfg: &ServerConfig, more: &str| room::on_screen(cfg, "glim", &json::parse_json(more).unwrap()).unwrap();
        let host = pick(&left, r#"{"images":"host"}"#);
        assert_eq!((host.per_model[0].1.images_by_default, host.per_model[0].1.images_left_out.clone()), (false, None), "asked for by name");
        let o = &pick(&host, r#"{"images":null}"#).per_model[0].1;
        assert_eq!((o.vision_patches, o.vision_device, o.images_by_default), (None, None, true));
    }

    /// Kept prompt positions (`--prefix-cache`), Qwen4's lookup table (`--ple-tier`) and the read-only host
    /// memory store (`--cache-ram`) join the room record without changing any format.
    #[test]
    fn the_model_screen_changes_tiers_and_caches_and_shows_host_cache_ram() {
        use crate::engine::direct_hbm::{with_test_probes, TestFixture, SCAL_OVERHEAD, TEST_CARD_BYTES};
        use crate::server::{admission::host_cache_of, direct, room};
        if alone_with(&[(ALONE_KEY, "tiers")]).is_some() {
            return;
        }
        let (root, reg, q3_dir, mg_dir, _, common_h6, _) = direct_site("tiers");
        let q4_dir = root.0.join("models/q4");
        let mut e = build_embed_harness(&[("glim", false, None), ("q4", false, None), ("q3", false, None)], 65_536, 64, 1, Vec::new(), None);
        {
            let state = Arc::get_mut(&mut e.h.state).unwrap();
            (state.cfg.mock_engine, state.cfg.vision, state.cfg.max_ctx) = (None, false, 65_536);
            (state.cfg.prefix_slots, state.cfg.prefix_cache_asked) = (8, false);
            state.host_cache = Some(Arc::new(crate::cache_ram::SharedCache::new(16 << 30, 0, false, true).budget_named(true)));
            state.cfg.models = vec![
                ModelSpecEntry { id: "glim".into(), dir: mg_dir.clone() },
                ModelSpecEntry { id: "q4".into(), dir: q4_dir.clone() },
                ModelSpecEntry { id: "q3".into(), dir: q3_dir.clone() },
            ];
            let glim_own = ModelRunOptions { max_ctx: Some(65_536), parallel: Some(1), precision: Some(crate::engine::fp8_graph::WeightPrecision::Bf16), ..Default::default() };
            let q4_own = ModelRunOptions { max_ctx: Some(16_384), parallel: Some(2), precision: Some(crate::engine::fp8_graph::WeightPrecision::Bf16), ..Default::default() };
            let q3_own = ModelRunOptions { max_ctx: Some(65_536), parallel: Some(1), precision: Some(crate::engine::fp8_graph::WeightPrecision::Bf16), ..Default::default() };
            state.cfg.per_model = vec![("glim".into(), glim_own), ("q4".into(), q4_own), ("q3".into(), q3_own)];
            state.models[0].dir = mg_dir;
            state.models[1].dir = q4_dir;
            state.models[2].dir = q3_dir;
        }
        let q3_ids = ["q3".to_string()];
        let q4_ids = ["q4".to_string()];
        let mg_ids = ["glim".to_string()];
        let owners = [
            Some(DirectAliases { ids: &q3_ids, h6: common_h6.clone(), profile: None }),
            Some(DirectAliases { ids: &q4_ids, h6: common_h6.clone(), profile: None }),
            Some(DirectAliases { ids: &mg_ids, h6: common_h6, profile: None }),
            None,
            None,
            None,
        ];
        let sel = Selection::from_owners(&owners, DirectDefaults::default(), None, None);
        let _scoped = direct::scope_selection(&sel);
        let req = crate::server::http_io::HttpRequest {
            method: "POST".into(),
            target: "/gaudium/engine".into(),
            path: "/gaudium/engine".into(),
            query: HashMap::new(),
            headers: [("content-type", "application/json"), ("sec-fetch-site", "same-origin")].map(|(k, v)| (k.into(), v.into())).into(),
            body: Vec::new(),
            streamed: None,
        };
        let ask = |card: u64, id: &str, action: &str, more: &str| {
            crate::signals::term_flag().store(false, std::sync::atomic::Ordering::Release);
            let body = json::parse_json(&format!(r#"{{"action":"{action}","id":"{id}"{more}}}"#)).unwrap();
            let out = Arc::new(Mutex::new(Vec::new()));
            let mut conn = crate::server::conn::Conn::memory(Arc::clone(&out));
            let cards = TestFixture::from_cards(&[("01:00.0", 0, Some(card))], Ok(Some("/dev/accel/accel_controlD0".into())));
            with_test_probes(cards, || crate::server::registry::handle_in(&e.h.state, &req, true, &mut conn, action, &body, &reg, &|| Ok(())));
            let text = String::from_utf8(out.lock().unwrap().clone()).unwrap();
            let (head, body) = text.split_once("\r\n\r\n").unwrap();
            (head.starts_with("HTTP/1.1 200"), body.to_string())
        };
        let options_of = |card: u64, id: &str, more: &str| {
            let (ok, body) = ask(card, id, "load_options", more);
            assert!(ok, "{id}: {body}");
            json::parse_json(&body).unwrap()
        };

        // Muse Glimmer: no Qwen4 PLE table, 16 max kept positions, read-only 16 GiB cacheRam budget
        let glim_view = options_of(TEST_CARD_BYTES, "glim", "");
        assert!(matches!(glim_view.get("ple"), Some(JsonValue::Null)), "{}", glim_view.dump());
        let cr = glim_view.get("cacheRam").unwrap();
        assert_eq!(
            (cr.get("budget").unwrap().as_u64(), cr.get("used").unwrap().as_u64(), cr.get("named").unwrap().as_bool()),
            (Some(16 << 30), Some(0), Some(true)),
            "{}",
            cr.dump()
        );
        let kept = glim_view.get("kept").unwrap();
        assert_eq!(
            (kept.get("start").unwrap().as_str(), kept.get("default").unwrap().as_u64(), kept.get("most").unwrap().as_u64()),
            (Some("auto"), Some(8), Some(16)),
            "{}",
            kept.dump()
        );
        assert!(kept.get("fits").unwrap().as_u64().unwrap() >= 8, "{}", kept.dump());

        // Single-lane Qwen3 keeps at most 1 resident prefix on the card
        let q3_view = options_of(TEST_CARD_BYTES, "q3", "");
        assert_eq!(q3_view.get("kept").unwrap().get("most").unwrap().as_u64(), Some(1), "{}", q3_view.dump());
        let (ok, why) = ask(TEST_CARD_BYTES, "q3", "set_context", r#","context":65536,"kept":2"#);
        assert!(!ok && why.contains("at most 1") && !reg.join("pending").exists(), "{why}");

        // Tight card for Glimmer where only 2 kept positions fit: automatic and 2 pass, 3 is refused
        let bytes_with = |choice: &str| {
            let v = json::parse_json(&format!(r#"{{"kept":{choice}}}"#)).unwrap();
            let mut cfg = room::on_screen(&e.h.state.cfg, "glim", &v).unwrap();
            with_test_probes(TestFixture::from_cards(&[("01:00.0", 0, Some(TEST_CARD_BYTES))], Ok(Some("/dev/accel/accel_controlD0".into()))), || {
                direct::plan(&mut cfg, "glim", Some(TEST_CARD_BYTES)).unwrap().unwrap().bytes
            })
        };
        let (b0, b2, b3) = (bytes_with(r#""off""#), bytes_with("2"), bytes_with("3"));
        assert!(b0 < b2 && b2 < b3, "{b0} {b2} {b3}");
        let tight = b2 + SCAL_OVERHEAD;
        let tight_view = options_of(tight, "glim", "");
        assert_eq!(
            (tight_view.get("kept").unwrap().get("fits").unwrap().as_u64(), tight_view.get("kept").unwrap().get("auto").unwrap().as_u64()),
            (Some(2), Some(2)),
            "{}",
            tight_view.dump()
        );
        let (ok, why) = ask(tight, "glim", "set_context", r#","context":65536,"kept":3"#);
        assert!(!ok && why.contains("At most 2") && !reg.join("pending").exists(), "{why}");
        assert!(ask(tight, "glim", "set_context", r#","context":65536,"kept":"auto""#).0);
        let _ = fs::remove_file(reg.join("pending"));

        // Invalid kept/ple requests are refused cleanly
        for (id, wrong) in [
            ("glim", r#""kept":0"#),
            ("glim", r#""kept":17"#),
            ("glim", r#""kept":"maybe""#),
            ("glim", r#""ple":"nvme""#),
            ("q4", r#""ple":"hbm""#),
            ("q4", r#""ple":"tape""#),
        ] {
            let ctx = if id == "q4" { 16384 } else { 65536 };
            let (ok, body) = ask(TEST_CARD_BYTES, id, "set_context", &format!(r#","context":{ctx},{wrong}"#));
            assert!(!ok && !reg.join("pending").exists(), "{id} {wrong}: {body}");
        }

        // Qwen4 offers its lookup table, greys out card memory ("hbm") with Direct's refusal reason, and saves kept + ple in one line
        let q4_view = options_of(TEST_CARD_BYTES, "q4", "");
        let ple = q4_view.get("ple").unwrap();
        assert_eq!(ple.get("start").unwrap().as_str(), Some("auto"), "{}", ple.dump());
        assert!(ple.get("bytes").unwrap().as_u64().unwrap() > 0, "{}", ple.dump());
        let opts = ple.get("options").unwrap().as_array().unwrap();
        let hbm_opt = opts.iter().find(|o| o.get("value").and_then(JsonValue::as_str) == Some("hbm")).unwrap();
        assert!(hbm_opt.get("refused").and_then(JsonValue::as_str).is_some_and(|r| r.contains("HBM placement is not supported")), "{}", hbm_opt.dump());
        let nvme_opt = opts.iter().find(|o| o.get("value").and_then(JsonValue::as_str) == Some("nvme")).unwrap();
        assert!(matches!(nvme_opt.get("refused"), Some(JsonValue::Null)), "{}", nvme_opt.dump());

        assert_eq!(q4_view.get("kept").unwrap().get("most").unwrap().as_u64(), Some(16), "{}", q4_view.dump());
        let (ok, body) = ask(TEST_CARD_BYTES, "q4", "set_context", r#","context":16384,"kept":3,"ple":"nvme""#);
        assert!(ok, "{body}");
        assert_eq!(fs::read_to_string(reg.join("pending")).unwrap(), concat!(r#"{"context":16384,"kept":3,"ple":"nvme","id":"q4"}"#, "\n"));
        let change_id = json::parse_json(&body).unwrap().get("change").unwrap().as_str().unwrap().to_string();

        let mut restored = e.h.state.cfg.clone();
        assert_eq!(restore_from_with(&mut restored, &reg, Some(&mut sel.clone())), Ok(true));
        let q4_after = &restored.per_model.iter().find(|(id, _)| id == "q4").unwrap().1;
        assert_eq!(q4_after.prefix_cache, Some((3, true)));
        assert_eq!(q4_after.ple_tier, Some("nvme".parse().unwrap()));
        assert_eq!(q4_after.precision, Some(crate::engine::fp8_graph::WeightPrecision::Bf16), "no format changes");

        // `null` restores the startup defaults, and `undo` restores the state before the edit
        let reset = room::on_screen(&restored, "q4", &json::parse_json(r#"{"kept":null,"ple":null}"#).unwrap()).unwrap();
        let q4_reset = &reset.per_model.iter().find(|(id, _)| id == "q4").unwrap().1;
        assert_eq!((q4_reset.prefix_cache, q4_reset.ple_tier), (None, None));
        fs::rename(reg.join("trial"), reg.join("active")).unwrap();
        let (ok, body) = ask(TEST_CARD_BYTES, "q4", "undo", &format!(r#","change":"{change_id}""#));
        assert!(ok, "{body}");
        assert_eq!(fs::read_to_string(reg.join("pending")).unwrap(), "");

        // `host_cache_of` respects per-model `prefix_cache` when global `prefix_slots == 0`
        let mut cache_cfg = e.h.state.cfg.clone();
        cache_cfg.prefix_slots = 0;
        cache_cfg.cache_ram_bytes = Some(1 << 20);
        assert!(host_cache_of(&cache_cfg).unwrap().is_none());
        cache_cfg.per_model[0].1.prefix_cache = Some((4, true));
        assert!(host_cache_of(&cache_cfg).unwrap().is_some());
    }

    /// Default draft tokens (`--draft-tokens`) sit beside the slots in the room record, reflect multi-slot and
    /// drafter-less limits, and never change a format.
    #[test]
    fn the_model_screen_changes_default_draft_tokens_beside_slots_and_drafter() {
        use crate::engine::direct_hbm::{with_test_probes, TestFixture, TEST_CARD_BYTES};
        use crate::engine::shared::spec::DraftTokens;
        use crate::server::{direct, room};
        if alone_with(&[(ALONE_KEY, "drafts")]).is_some() {
            return;
        }
        let (root, reg, q3_dir, mg_dir, _, common_h6, _) = direct_site("draft-tokens-room");
        let heads = root.0.join("heads");
        fs::create_dir_all(&heads).unwrap();
        let mut df_args = crate::dfusion::Arguments::default();
        df_args.set("--dfusion-file", heads.join("default.dfusion").display().to_string()).unwrap();
        df_args.set("--dfusion-model", "glim".into()).unwrap();
        let df_opts = df_args.finish().unwrap().unwrap();
        let mut e = build_embed_harness(&[("glim", false, None), ("q3", false, None)], 65_536, 64, 1, Vec::new(), None);
        {
            let state = Arc::get_mut(&mut e.h.state).unwrap();
            (state.cfg.mock_engine, state.cfg.vision, state.cfg.max_ctx) = (None, false, 65_536);
            state.cfg.dfusion = Some(df_opts);
            state.cfg.models = vec![
                ModelSpecEntry { id: "glim".into(), dir: mg_dir.clone() },
                ModelSpecEntry { id: "q3".into(), dir: q3_dir.clone() },
            ];
            let glim_own = ModelRunOptions {
                max_ctx: Some(65_536),
                parallel: Some(1),
                precision: Some(crate::engine::fp8_graph::WeightPrecision::Bf16),
                ..Default::default()
            };
            let q3_own = ModelRunOptions {
                max_ctx: Some(65_536),
                parallel: Some(1),
                precision: Some(crate::engine::fp8_graph::WeightPrecision::Bf16),
                ..Default::default()
            };
            state.cfg.per_model = vec![("glim".into(), glim_own), ("q3".into(), q3_own)];
            state.models[0].dir = mg_dir;
            state.models[1].dir = q3_dir;
        }
        let q3_ids = ["q3".to_string()];
        let mg_ids = ["glim".to_string()];
        let owners = [
            Some(DirectAliases { ids: &q3_ids, h6: common_h6.clone(), profile: None }),
            None,
            Some(DirectAliases { ids: &mg_ids, h6: common_h6, profile: None }),
            None,
            None,
            None,
        ];
        let sel = Selection::from_owners(&owners, DirectDefaults::default(), None, None);
        let _scoped = direct::scope_selection(&sel);
        let req = crate::server::http_io::HttpRequest {
            method: "POST".into(),
            target: "/gaudium/engine".into(),
            path: "/gaudium/engine".into(),
            query: HashMap::new(),
            headers: [("content-type", "application/json"), ("sec-fetch-site", "same-origin")]
                .map(|(k, v)| (k.into(), v.into()))
                .into(),
            body: Vec::new(),
            streamed: None,
        };
        let ask = |id: &str, action: &str, more: &str| {
            crate::signals::term_flag().store(false, std::sync::atomic::Ordering::Release);
            let body = json::parse_json(&format!(r#"{{"action":"{action}","id":"{id}"{more}}}"#)).unwrap();
            let out = Arc::new(Mutex::new(Vec::new()));
            let mut conn = crate::server::conn::Conn::memory(Arc::clone(&out));
            let cards = TestFixture::from_cards(&[("01:00.0", 0, Some(TEST_CARD_BYTES))], Ok(Some("/dev/accel/accel_controlD0".into())));
            with_test_probes(cards, || crate::server::registry::handle_in(&e.h.state, &req, true, &mut conn, action, &body, &reg, &|| Ok(())));
            let text = String::from_utf8(out.lock().unwrap().clone()).unwrap();
            let (head, body) = text.split_once("\r\n\r\n").unwrap();
            (head.starts_with("HTTP/1.1 200"), body.to_string())
        };
        let options_of = |id: &str, more: &str| {
            let (ok, body) = ask(id, "load_options", more);
            assert!(ok, "{id}: {body}");
            json::parse_json(&body).unwrap()
        };

        let cat = json::parse_json(&format!("{{{}}}", room::catalog(&e.h.state.cfg, "glim"))).unwrap();
        assert_eq!(cat.get("draftsStart").and_then(JsonValue::as_str), Some("auto"));
        assert!(matches!(cat.get("draftsSet"), Some(JsonValue::Null)));

        let glim_1 = options_of("glim", "");
        let dt_1 = glim_1.get("draftTokens").unwrap();
        assert_eq!(
            (
                dt_1.get("start").and_then(JsonValue::as_str),
                dt_1.get("max").and_then(JsonValue::as_u64),
                dt_1.get("drafter").and_then(JsonValue::as_str),
                dt_1.get("sampled").and_then(JsonValue::as_bool),
            ),
            (Some("auto"), Some(15), Some("dfusion"), Some(true)),
            "{}",
            dt_1.dump()
        );
        assert!(matches!(dt_1.get("refused"), Some(JsonValue::Null)), "{}", dt_1.dump());

        // At 2 slots DFusion seed does not draft, so max drops to 0 with a slot-specific reason and fixed drafts are refused.
        let glim_2 = options_of("glim", r#","slots":2"#);
        let dt_2 = glim_2.get("draftTokens").unwrap();
        assert_eq!(dt_2.get("max").and_then(JsonValue::as_u64), Some(0), "{}", dt_2.dump());
        assert!(dt_2.get("reason").and_then(JsonValue::as_str).unwrap().contains("With 2 slots"), "{}", dt_2.dump());
        assert!(matches!(dt_2.get("refused"), Some(JsonValue::Null)), "{}", dt_2.dump());

        let glim_2_bad = options_of("glim", r#","slots":2,"drafts":"5""#);
        assert!(
            glim_2_bad.get("draftTokens").unwrap().get("refused").and_then(JsonValue::as_str).unwrap().contains("without a drafter"),
            "{}",
            glim_2_bad.dump()
        );

        let q3_0 = options_of("q3", "");
        assert_eq!(q3_0.get("draftTokens").unwrap().get("max").and_then(JsonValue::as_u64), Some(0));
        assert!(q3_0.get("draftTokens").unwrap().get("reason").and_then(JsonValue::as_str).unwrap().contains("no drafter"));

        for bad in [
            r#","context":65536,"drafts":16"#,
            r#","context":65536,"drafts":"many""#,
            r#","context":65536,"slots":2,"drafts":5"#,
        ] {
            let (ok, why) = ask("glim", "set_context", bad);
            assert!(!ok && !reg.join("pending").exists(), "{bad}: {why}");
        }

        let (ok, body) = ask("glim", "set_context", r#","context":65536,"drafts":"max:7""#);
        assert!(ok, "{body}");
        let change_id = json::parse_json(&body).unwrap().get("change").unwrap().as_str().unwrap().to_string();
        let pending = fs::read_to_string(reg.join("pending")).unwrap();
        assert!(pending.contains(r#""drafts":"max:7""#), "{pending}");

        let mut restored = e.h.state.cfg.clone();
        let cards = TestFixture::from_cards(&[("01:00.0", 0, Some(TEST_CARD_BYTES))], Ok(Some("/dev/accel/accel_controlD0".into())));
        assert_eq!(
            with_test_probes(cards, || restore_from_with(&mut restored, &reg, Some(&mut sel.clone()))),
            Ok(true)
        );
        assert_eq!(restored.per_model[0].1.draft_tokens, Some(DraftTokens::UpTo(7)));
        let cat_after = json::parse_json(&format!("{{{}}}", room::catalog(&restored, "glim"))).unwrap();
        assert_eq!(cat_after.get("draftsSet").and_then(JsonValue::as_str), Some("max:7"));
        let reset = room::on_screen(&restored, "glim", &json::parse_json(r#"{"drafts":null}"#).unwrap()).unwrap();
        assert_eq!(reset.per_model[0].1.draft_tokens, None);
        fs::rename(reg.join("trial"), reg.join("active")).unwrap();
        let (ok, body) = ask("glim", "undo", &format!(r#","change":"{change_id}""#));
        assert!(ok, "{body}");
        assert_eq!(fs::read_to_string(reg.join("pending")).unwrap(), "");
    }
    /// Runs this test again alone, in a process with `vars`; `None` in that process.
    fn alone_with(vars: &[(&str, &str)]) -> Option<()> {
        if vars.iter().all(|(k, v)| std::env::var(k).is_ok_and(|own| own == *v)) {
            return None;
        }
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .env_remove("GAUDIUM_FP8_ACT")
            .env_remove("GAUDIUM_CARDS")
            .env_remove(crate::engine::multi_card::seat::LAUNCH)
            .env_remove("IG_PCI")
            .envs(vars.iter().copied())
            .args(["--exact", std::thread::current().name().unwrap()])
            .output()
            .unwrap();
        assert!(child.status.success() && String::from_utf8_lossy(&child.stdout).contains("1 passed"), "{child:?}");
        Some(())
    }

    fn ctx_of(cfg: &ServerConfig, id: &str) -> Option<u64> {
        cfg.per_model.iter().find(|(k, _)| k == id).and_then(|(_, o)| o.max_ctx)
    }

    #[test]
    fn the_start_log_reports_the_context_admitted_per_slot() {
        use crate::engine::rope::RopeScaling;
        use crate::server::{ctx_budget::CtxBudget, served_max_ctx};

        let (root, _, q3, _, _, _, mut cfg) = direct_site("served-context-log");
        fs::write(q3.join("config.json"), QWEN3_CFG.replace("40960", "131072")).unwrap();
        let q4 = root.0.join("models/q4");
        cfg.models = vec![
            ModelSpecEntry { id: "capped".into(), dir: q3.clone() },
            ModelSpecEntry { id: "full-budget".into(), dir: q4.clone() },
        ];
        cfg.per_model = [
            ("capped", ModelFamily::Qwen3, RopeScaling::Off),
            ("full-budget", ModelFamily::Qwen4Moe, RopeScaling::Auto),
        ].into_iter().map(|(id, family, rope_scaling)| (id.into(), ModelRunOptions {
            max_ctx: Some(1_048_576),
            parallel: Some(4),
            direct_family: Some(family),
            rope_scaling,
            ..Default::default()
        })).collect();

        for (id, dir, expected, total) in [
            ("capped", q3, 131_072, 524_288),
            ("full-budget", q4, 262_144, 1_048_576),
        ] {
            let max_ctx = served_max_ctx(&cfg, id, &dir);
            assert_eq!(max_ctx, expected, "{id}");
            let line = CtxBudget::of(&cfg, id).log_line(id, max_ctx).unwrap();
            assert!(line.contains(&format!("context {total} tokens in total, 4 parallel slots of {max_ctx} tokens each")), "{line}");
            assert_eq!(line.contains("1048576 tokens configured"), id == "capped");
        }
    }

    #[test]
    fn occupied_port_leaves_no_served_format_catalog() {
        use std::net::TcpListener;

        let (_root, _, _, _, h6, _, mut cfg) = direct_site("occupied-port");
        let reservation = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = reservation.local_addr().unwrap();
        cfg.host = addr.ip().to_string();
        cfg.port = addr.port();
        cfg.lazy = true;
        cfg.mock_engine = Some(100.0);
        let id = "occupied-port-q3";
        cfg.models[0].id = id.into();
        cfg.per_model[0].0 = id.into();
        let ids = [id.into()];
        let err = crate::server::run_routed_server(cfg, q3_owner(&ids, h6), None, None).unwrap_err();
        assert!(err.contains(&format!("bind {addr}:")), "{err}");
        assert!(crate::server::formats::served(id).is_none(), "failed start published its formats");
        assert!(crate::server::direct::family_of(id).is_none(), "failed start published its owner");
    }

    fn q3_owner(ids: &[String], h6: PathBuf) -> [Option<DirectAliases<'_>>; 6] {
        [Some(DirectAliases { ids, h6, profile: None }), None, None, None, None, None]
    }

    /// The memory check behind the restore refuses single models. Where the trial changed such a model, the start
    /// ends, and the next one has its accepted settings.
    #[test]
    fn a_trial_is_not_confirmed_when_its_own_model_is_refused() {
        use crate::server::direct::{Comparison, Route};
        use crate::server::registry::{commit, restore_with};
        if alone_with(&[(ALONE_KEY, "refused-trial")]).is_some() {
            return;
        }
        let (base, model, mut cfg) = setup("registry-refused-trial");
        cfg.max_ctx = 8192;
        cfg.models.push(ModelSpecEntry { id: "other".into(), dir: model.0.clone() });
        std::env::set_var("GAUDIUM_MODEL_REGISTRY", &base.0);
        let saved = "{\"context\":4096,\"id\":\"other\"}\n";
        publish(&base.0, "active", saved).unwrap();
        let card = 100 << 30;
        let start = |pending: &str, too_large: &str| {
            publish(&base.0, "pending", pending).unwrap();
            let mut cfg = cfg.clone();
            restore_with(&mut cfg, None).unwrap();
            let route = |id: &str| Route::Glimmer { h6: "unused".into(), profile: None, bytes: if id == too_large { card } else { 1 }, beside: None };
            let routes = Comparison::Aliases(["first", "other"].map(|id| (id.to_string(), route(id))).into());
            let refused = launch_checks(&cfg, Some(card), Some(&routes))?;
            commit().unwrap();
            Ok::<_, String>(refused.into_keys().collect::<Vec<_>>())
        };
        let active = || fs::read_to_string(base.0.join("active")).unwrap();
        let changed = format!("{saved}{{\"context\":8192,\"id\":\"first\"}}\n");
        let err = start(&changed, "first").unwrap_err();
        assert!(err.contains("model registry: first needs"), "{err}");
        assert!(start("", "other").is_err(), "a removed entry is a change too");
        assert_eq!(active(), saved);
        assert_eq!(start(&changed, "other").unwrap(), ["other"], "a model the trial did not touch is only left out");
        assert_eq!(active(), changed);
    }

    #[test]
    fn only_the_entries_of_a_refused_model_hold_a_trial_back() {
        use crate::server::registry::check_changes;
        let refused = Refusals::from([("first".to_string(), "does not fit".to_string())]);
        let holds = |old: &str, new: &str| check_changes(old, new, &refused).is_err_and(|e| e.contains("does not fit"));
        let (small, large) = (r#"{"id":"first","context":4096}"#, r#"{"id":"first","context":8192}"#);
        let (other, head) = (r#"{"id":"other","context":4096}"#, r#"{"head":"new.dfusion","id":"First"}"#);
        for (old, new) in [("", small), (small, ""), ("", head), (head, "")] {
            assert!(holds(old, new), "{old} -> {new}");
        }
        assert!(holds(&format!("{small}\n{large}"), &format!("{large}\n{small}")), "the last one counts");
        assert!(!holds(&format!("not json\n{small}"), &format!("{other}\n{small}")));
        assert!(!holds(&format!("{small}\n{other}"), small));
    }

    /// A machine without a card, or one whose card is resetting, takes no load that a check of its size could
    /// have refused: neither at a start nor while the server runs.
    #[test]
    fn no_live_check_passes_without_a_readable_default_card() {
        use crate::engine::direct_hbm::{with_test_probes, TestFixture, NO_CARD, TEST_CARD_BYTES};
        use crate::server::{context, direct, formats, registry::register};
        type Check<'a> = (&'a str, Box<dyn Fn() -> Result<(), String> + 'a>);

        if alone_with(&[(ALONE_KEY, "no-default-card")]).is_some() {
            return;
        }
        let (root, reg, q3_dir, _, h6, _, mut cfg) = direct_site("no-default-card");
        cfg.kernels_dir = root.0.clone();
        let cfg = cfg;
        let ids = ["first".to_string()];
        let of = || Selection::from_owners(&q3_owner(&ids, h6.clone()), DirectDefaults::default(), None, None);
        let line = add_line("new", &q3_dir, 8192);
        let request = json::parse_json(&line).unwrap();
        let fp8 = json::parse_json(r#"{"weights":"fp8","keys":"bf16","values":"bf16","drafter":"none","draft":null}"#).unwrap();
        let state = build_embed_harness(&[("first", false, None)], 65_536, 64, 1, Vec::new(), None).h.state;
        let absent = || TestFixture::from_cards(&[], Ok(None));
        let readable = || TestFixture::from_cards(
            &[("01:00.0", 0, Some(TEST_CARD_BYTES))],
            Ok(Some("/dev/accel/accel_controlD0".into())),
        );
        let scoped = |check: &dyn Fn() -> Result<(), String>| {
            let selection = of();
            let _scope = direct::scope_selection(&selection);
            check()
        };
        let add = |formats| register(&cfg, &reg, &request, Some(&mut of()), formats, &[], &|| Ok(())).map(drop);
        let checks: [Check; 6] = [
            ("registration", Box::new(|| add(None))),
            ("registration with formats", Box::new(|| add(Some(&fp8)))),
            ("change of context", Box::new(|| scoped(&|| context::check(&context::with(&cfg, "first", 16_384)?.0, "first").map(drop)))),
            ("change of formats", Box::new(|| scoped(&|| formats::record(&cfg, "first", &formats::asked(&cfg, "first", &fp8, &[])?).map(drop)))),
            ("context screen", Box::new(|| scoped(&|| context::describe(&state, &cfg, "first").map(drop)))),
            ("formats screen", Box::new(|| scoped(&|| formats::describe(&cfg, "first", &fp8, &[]).map(drop)))),
        ];
        for (what, check) in &checks {
            // (it passes with a card, so nothing else refuses it without one)
            with_test_probes(readable(), check).unwrap_or_else(|e| panic!("{what} with a card: {e}"));
            let err = with_test_probes(absent(), check).expect_err(what);
            assert!(err.contains(NO_CARD), "{what}: {err}");
        }

        // A restore fails as a whole and keeps the accepted entry for the next start.
        publish(&reg, "active", &format!("{line}\n")).unwrap();
        let (mut restored, mut selection) = (cfg.clone(), of());
        let err = with_test_probes(absent(), || restore_from_with(&mut restored, &reg, Some(&mut selection))).unwrap_err();
        assert!(err.contains("Direct alias new") && err.contains(NO_CARD), "{err}");
        assert_eq!(ids_of(&restored), ["first"]);
        assert!(selection.owner_for("new").is_none());
        assert_eq!(with_test_probes(readable(), || restore_from_with(&mut restored, &reg, Some(&mut selection))), Ok(false));
        assert_eq!(ids_of(&restored), ["first", "new"]);

        // A standalone server reaches its listener with a card only.
        let reservation = std::net::TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let mut alone = cfg.clone();
        alone.host = "127.0.0.1".into();
        alone.port = reservation.local_addr().unwrap().port();
        alone.lazy = true;
        alone.per_model.clear();
        alone.max_ctx = 4096;
        alone.parallel = 1;
        let mut q4 = alone.clone();
        q4.models = vec![ModelSpecEntry { id: "q4".into(), dir: root.0.join("models/q4") }];
        let starts: [Check; 2] = [
            ("--q3-direct", Box::new(|| direct::run_dspine_server(alone.clone(), &["--q3-direct"], h6.clone(), None))),
            ("--q4-direct", Box::new(|| direct::run_direct_server(q4.clone(), &["--q4-direct"], h6.clone(), None, None, None))),
        ];
        for (what, start) in &starts {
            let err = with_test_probes(absent(), start).unwrap_err();
            assert!(err.contains(NO_CARD), "{what}: {err}");
            let err = with_test_probes(readable(), start).unwrap_err();
            assert!(err.contains("bind 127.0.0.1:"), "{what} with a card: {err}");
        }
    }

    #[test]
    fn lazy_start_requires_readable_default_card() {
        use crate::engine::direct_hbm::{TestFixture, with_test_probes};
        use std::net::TcpListener;

        let (root, _, _, _, h6, _, mut cfg) = direct_site("review-default-card");
        let reservation = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        cfg.host = "127.0.0.1".into();
        cfg.port = reservation.local_addr().unwrap().port();
        cfg.lazy = true;
        cfg.kernels_dir = root.0.clone();
        let ids = ["first".into()];
        let err = with_test_probes(TestFixture::from_cards(&[], Ok(None)), || {
            crate::server::run_routed_server(cfg.clone(), q3_owner(&ids, h6.clone()), None, None)
        })
        .unwrap_err();
        assert!(err.contains("first") && err.contains("HBM size is unknown"), "{err}");

        let readable = TestFixture::from_cards(
            &[("01:00.0", 0, Some(crate::engine::direct_hbm::TEST_CARD_BYTES))],
            Ok(Some("/dev/accel/accel_controlD0".into())),
        );
        let err = with_test_probes(readable, || {
            crate::server::run_routed_server(cfg, q3_owner(&ids, h6), None, None)
        })
        .unwrap_err();
        assert!(err.contains(&format!("bind {}:", reservation.local_addr().unwrap())), "{err}");
    }

    #[test]
    fn restored_stock_profile_authenticates_short_h6_with_readable_card() {
        use crate::engine::direct_hbm::{TestFixture, with_test_probes};

        let (root, reg, q3_dir, _, h6, _, mut cfg) = direct_site("short-h6");
        publish(&reg, "active", &add_line("saved", &q3_dir, 4096)).unwrap();
        cfg.models.clear();
        cfg.per_model.clear();
        cfg.lazy = true;
        cfg.kernels_dir = root.0.clone();
        let defaults = DirectDefaults {
            h6: Some(h6),
            stock_nic: Some(root.0.clone()),
            ..Default::default()
        };
        let run = |card| with_test_probes(card, || {
            let mut cfg = cfg.clone();
            let mut selection = Selection::from_owners(&Default::default(), defaults.clone(), None, None);
            restore_from_with(&mut cfg, &reg, Some(&mut selection))?;
            crate::server::run_routed_server(cfg, selection.as_owners(), None, None)
        });

        let node = || Ok(Some("/dev/accel/accel_controlD0".into()));
        let unreadable = TestFixture::from_cards(&[], node());
        let err = run(unreadable).unwrap_err();
        assert!(err.contains("saved") && err.contains("the driver did not answer"), "{err}");

        let readable = TestFixture::from_cards(
            &[("01:00.0", 0, Some(crate::engine::direct_hbm::TEST_CARD_BYTES))],
            node(),
        );
        let err = run(readable).unwrap_err();
        assert!(err.contains("invalid Direct H6 extent"), "{err}");
    }

    /// A newly chosen DFusion file that its model cannot take ends the trial, also where the kept model has a saved
    /// context, which defers its admission, and another model could be served alone. Nothing of the trial stays.
    #[test]
    fn a_new_head_never_drops_a_kept_alias_with_a_saved_context() {
        let (root, reg, _q3_dir, _mg_dir, q3_h6, common_h6, mut cfg) = direct_site("new-head-ctx");
        let gemma_dir = root.0.join("models/gemma");
        let gemma_cfg = crate::engine::gemma4::tests::b31_config()
            .replacen(r#""vocab_size""#, r#""max_position_embeddings": 262144, "vocab_size""#, 1);
        write_checkpoint(&gemma_dir, &gemma_cfg);
        let head_file = root.0.join("heads/keep.dfusion");
        fs::create_dir_all(head_file.parent().unwrap()).unwrap();
        fs::write(&head_file, b"head").unwrap();
        let mut args = crate::dfusion::Arguments::default();
        args.set("--dfusion-file", head_file.to_str().unwrap().into()).unwrap();
        let mut options = args.finish().unwrap().unwrap();
        (options.model, options.origin) = (Some("first".into()), crate::dfusion::Origin::Kept);
        cfg.dfusion = Some(options);

        let kept = format!("{}\n{{\"context\":8192,\"id\":\"gemma\"}}\n", add_line("gemma", &gemma_dir, 4096));
        publish(&reg, "active", &kept).unwrap();
        publish(&reg, "pending", &format!("{kept}{{\"head\":\"keep.dfusion\",\"id\":\"gemma\"}}\n")).unwrap();
        let ids = ["first".to_string()];
        let defaults = DirectDefaults { h6: Some(common_h6.clone()), ..Default::default() };
        let mut sel = Selection::from_owners(&q3_owner(&ids, q3_h6.clone()), defaults, None, None);
        let mut trial = cfg.clone();
        let err = restore_from_with(&mut trial, &reg, Some(&mut sel)).unwrap_err();
        assert!(err.contains("Direct alias gemma"), "{err}");
        assert_eq!(ids_of(&trial), ["first"], "a refused trial leaves the configuration as it was");
        assert!(sel.owner_for("gemma").is_none());
        assert_eq!(trial.dfusion.as_ref().unwrap().model.as_deref(), Some("first"));

        // the next start has the kept model with its context
        assert_eq!(restore_from_with(&mut trial, &reg, Some(&mut sel)), Ok(false));
        assert_eq!((ids_of(&trial), ctx_of(&trial, "gemma")), (vec!["first", "gemma"], Some(8192)));

        // Also exercise the deferred fallback path: accepted alias with a stale saved context
        // (0 tokens, skipped by Phase 2) plus a new incompatible DFusion head must still reject
        // the trial rather than discarding the accepted alias.
        let stale_kept = format!("{}\n{{\"context\":0,\"id\":\"gemma\"}}\n", add_line("gemma", &gemma_dir, 4096));
        publish(&reg, "active", &stale_kept).unwrap();
        publish(&reg, "pending", &format!("{stale_kept}{{\"head\":\"keep.dfusion\",\"id\":\"gemma\"}}\n")).unwrap();
        let mut sel2 = Selection::from_owners(&q3_owner(&ids, q3_h6), DirectDefaults { h6: Some(common_h6), ..Default::default() }, None, None);
        let mut trial2 = cfg.clone();
        let err2 = restore_from_with(&mut trial2, &reg, Some(&mut sel2)).unwrap_err();
        assert!(err2.contains("Direct alias gemma"), "{err2}");
        assert_eq!(ids_of(&trial2), ["first"]);
        assert!(sel2.owner_for("gemma").is_none());
        assert_eq!(trial2.dfusion.as_ref().unwrap().model.as_deref(), Some("first"));
        assert_eq!(restore_from_with(&mut trial2, &reg, Some(&mut sel2)), Ok(false));
        assert_eq!((ids_of(&trial2), ctx_of(&trial2, "gemma")), (vec!["first", "gemma"], Some(4096)));
    }

    /// NemoChonk is one engine on all its cards, so the count of engines says nothing about the queue, which grants
    /// one card: the cards of the option and those of the environment (`GAUDIUM_CARDS`, `IG_PCI`) are counted.
    #[test]
    fn a_split_model_never_waits_in_the_queue_of_one_card() {
        use crate::server::{card_queue::tests::test_config, check_model_cards, direct::ONE_QUEUE};
        const TWO: &str = "01:00.0,02:00.0";
        if std::env::var_os(ALONE_KEY).is_none() {
            assert!(alone_with(&[(ALONE_KEY, "nemo-queue-gaudium"), ("GAUDIUM_CARDS", TWO)]).is_some());
            assert!(alone_with(&[(ALONE_KEY, "nemo-queue-ig"), ("IG_PCI", TWO)]).is_some());
            return;
        }
        let (root, reg, _q3_dir, _mg_dir, _q3_h6, common_h6, mut cfg) = direct_site("nemo-queue");
        let nano = root.0.join("models/nano");
        write_nano_checkpoint(&nano);
        let spec = crate::engine::model_spec(&nano).unwrap();
        let queue = test_config(&root.0);
        cfg.models = vec![ModelSpecEntry { id: "nano".into(), dir: nano.clone() }];
        cfg.card_queue = Some(queue.clone());
        let line = add_line("nano", &nano, 8192);
        let req = json::parse_json(&line).unwrap();
        for (cards, one) in [(Some("01:00.0"), true), (Some(TWO), false), (None, false)] {
            cfg.per_model = vec![("nano".into(), ModelRunOptions {
                cards: cards.map(str::to_string),
                direct_family: Some(ModelFamily::NemoChonk),
                ..Default::default()
            })];
            let refused = check_model_cards(&cfg, "nano", &spec).err();
            assert_eq!(refused.is_none(), one, "{cards:?}: {refused:?}");
            assert!(refused.is_none_or(|e| e.contains(ONE_QUEUE)));
            let mut free = cfg.clone();
            free.card_queue = None;
            check_model_cards(&free, "nano", &spec).unwrap();

            // live registration preflight and startup restore enforce the same resolved card rule
            let mut own = cfg.clone();
            own.models.clear();
            own.per_model[0].1.direct_family = None;
            let mut add_sel = Selection::from_owners(&Default::default(), DirectDefaults { h6: Some(common_h6.clone()), ..Default::default() }, None, None);
            let added = add_with(&mut own.clone(), &reg, &req, Some(&mut add_sel), true);
            assert_eq!(added.is_ok(), one, "add {cards:?}: {added:?}");
            assert!(added.err().is_none_or(|e| e.contains(ONE_QUEUE)));

            let mut sel = Selection::from_owners(&Default::default(), DirectDefaults { h6: Some(common_h6.clone()), ..Default::default() }, None, None);
            publish(&reg, "pending", &format!("{line}\n")).unwrap();
            let restored = restore_from_with(&mut own, &reg, Some(&mut sel));
            assert_eq!(restored.is_ok(), one, "restore {cards:?}: {restored:?}");
            assert!(restored.err().is_none_or(|e| e.contains(ONE_QUEUE)));
        }
        // the last places before the ranks are started (`Route::load` and `open_live_for_alias`)
        let two = crate::engine::nemochonk::cards::pci::parse_pci_list(TWO).unwrap();
        let route = crate::server::direct::Route::NemoChonk {
            alias: "nano".into(), h6: common_h6.clone(), profile: None, bytes: 1, per_card_bytes: vec![1, 1],
            per_card_usable: vec![1, 1],
            formats: crate::engine::nemochonk::cards::stage_loader::StageFormats::BF16, cards: two,
            transport: crate::engine::nemochonk::cards::transport::TransportConfig::default().kind, options_off: Vec::new(),
        };
        let mut engine = crate::engine::EngineConfig::new(nano, PathBuf::new());
        assert!(matches!(route.load(&engine, Some(&queue)), Err(e) if e == ONE_QUEUE));
        engine.cards = None;
        assert!(matches!(
            crate::engine::nemochonk::runtime::engine::open_live_for_alias(&engine, &common_h6, Some((queue.owner.as_str(), queue.dir.as_path())), None, "nano"),
            Err(e) if e == ONE_QUEUE
        ));
        engine.cards = Some(TWO.into());
        assert!(matches!(
            crate::engine::nemochonk::runtime::engine::open_live_for_alias(&engine, &common_h6, Some((queue.owner.as_str(), queue.dir.as_path())), None, "nano"),
            Err(e) if e == ONE_QUEUE
        ));
    }

    /// Environment-selected replicas (`GAUDIUM_CARDS`) on non-NemoChonk Direct aliases must be
    /// enforced during early admission (`cards_of`, `check_model_cards`, `add_with_capacity`,
    /// `restore_from_with_capacity`) — refusing multi-card queues, multi-card embeddings, and
    /// missing launchers — while an explicit per-alias `--cards` overrides `GAUDIUM_CARDS`.
    #[test]
    fn env_selected_replicas_enforce_early_admission_and_respect_explicit_overrides() {
        use crate::engine::direct_hbm::{with_test_probes, TestFixture, TEST_CARD_BYTES};
        use crate::engine::multi_card::seat::LAUNCH;
        use crate::server::{
            card_queue::tests::test_config,
            cards_of, check_model_cards,
            direct::ONE_QUEUE,
            registry::{add_with_capacity, restore_from_with_capacity},
        };
        const TWO: &str = "01:00.0,02:00.0";
        const LAUNCHER: &str = "card-launch --only {pci} --";
        if std::env::var_os(ALONE_KEY).is_none() {
            assert!(alone_with(&[(ALONE_KEY, "env-replicas-launched"), ("GAUDIUM_CARDS", TWO), (LAUNCH, LAUNCHER)]).is_some());
            assert!(alone_with(&[(ALONE_KEY, "env-replicas-nolaunch"), ("GAUDIUM_CARDS", TWO)]).is_some());
            return;
        }
        let mode = std::env::var(ALONE_KEY).unwrap();
        let (root, reg, _q3_dir, _mg_dir, q3_h6, common_h6, mut cfg) = direct_site(&mode);
        let gemma_dir = root.0.join("models/gemma-env");
        let gemma_cfg = crate::engine::gemma4::tests::b31_config()
            .replacen(r#""vocab_size""#, r#""max_position_embeddings": 262144, "vocab_size""#, 1);
        write_checkpoint(&gemma_dir, &gemma_cfg);
        let spec = crate::engine::model_spec(&gemma_dir).unwrap();
        let queue = test_config(&root.0);
        cfg.models.push(ModelSpecEntry { id: "gemma".into(), dir: gemma_dir.clone() });
        cfg.per_model.push((
            "gemma".into(),
            ModelRunOptions {
                direct_family: Some(ModelFamily::Gemma4),
                max_ctx: Some(8192),
                parallel: Some(1),
                ..Default::default()
            },
        ));
        cfg.per_model[0].1.cards = Some("01:00.0".into());

        if mode == "env-replicas-nolaunch" {
            let err = check_model_cards(&cfg, "gemma", &spec).unwrap_err();
            assert!(err.contains(LAUNCH), "missing launcher for GAUDIUM_CARDS must fail early: {err}");
            return;
        }

        // 1. With one-card queue and NO explicit `--cards` on Gemma, `GAUDIUM_CARDS=01:00.0,02:00.0`
        //    is refused at early admission (cards_of, check_model_cards, add, restore).
        let mut queued = cfg.clone();
        queued.card_queue = Some(queue);
        assert!(cards_of(&queued, "gemma").unwrap_err().contains(ONE_QUEUE));
        assert!(check_model_cards(&queued, "gemma", &spec).unwrap_err().contains(ONE_QUEUE));

        let ids = ["first".to_string()];
        let defaults = DirectDefaults { h6: Some(common_h6), ..Default::default() };
        let of = || Selection::from_owners(&q3_owner(&ids, q3_h6.clone()), defaults.clone(), None, None);
        let gemma_line = add_line("gemma", &gemma_dir, 8192);
        let gemma_req = json::parse_json(&gemma_line).unwrap();
        let fixture = TestFixture::from_cards(
            &[("01:00.0", 0, Some(TEST_CARD_BYTES)), ("02:00.0", 1, Some(TEST_CARD_BYTES))],
            Err("this machine has 8 cards: name the control node in GAUDIUM_CARD_CONTROL".into()),
        );
        with_test_probes(fixture, || {
            let mut reg_base = queued.clone();
            reg_base.models.retain(|m| m.id != "gemma");
            reg_base.per_model.retain(|(k, _)| k != "gemma");
            let add_err = add_with_capacity(
                &mut reg_base.clone(),
                &reg,
                &gemma_req,
                Some(&mut of()),
                true,
                &crate::server::context::capacity_for,
            )
            .unwrap_err();
            assert!(add_err.contains(ONE_QUEUE), "add must reject env replicas under queue: {add_err}");

            publish(&reg, "active", "").unwrap();
            publish(&reg, "pending", &format!("{gemma_line}\n")).unwrap();
            let restore_err = restore_from_with_capacity(
                &mut reg_base.clone(),
                &reg,
                Some(&mut of()),
                &crate::server::context::capacity_for,
            )
            .unwrap_err();
            assert!(restore_err.contains(ONE_QUEUE), "restore must reject env replicas under queue: {restore_err}");

            // 2. Explicit single-card `--cards 01:00.0` overrides `GAUDIUM_CARDS=01:00.0,02:00.0`
            //    and passes early admission even under the one-card queue.
            let mut overridden = queued.clone();
            overridden.per_model.iter_mut().find(|(k, _)| k == "gemma").unwrap().1.cards =
                Some("01:00.0".into());
            assert_eq!(cards_of(&overridden, "gemma"), Ok(1));
            assert_eq!(check_model_cards(&overridden, "gemma", &spec).unwrap().3, 1);

            let mut reg_override = reg_base.clone();
            reg_override.per_model.push((
                "gemma".into(),
                ModelRunOptions { cards: Some("01:00.0".into()), ..Default::default() },
            ));
            add_with_capacity(
                &mut reg_override.clone(),
                &reg,
                &gemma_req,
                Some(&mut of()),
                true,
                &crate::server::context::capacity_for,
            )
            .unwrap();
            publish(&reg, "pending", &format!("{gemma_line}\n")).unwrap();
            assert_eq!(
                restore_from_with_capacity(
                    &mut reg_override.clone(),
                    &reg,
                    Some(&mut of()),
                    &crate::server::context::capacity_for,
                ),
                Ok(true)
            );
        });

        // 3. Without a card queue, `cards_of` counts both env replicas, refuses multi-card
        //    embedding aliases, allows explicit single-card override, and fails closed on empty `--cards`.
        assert_eq!(cards_of(&cfg, "gemma"), Ok(2));
        // (the buffers of the prompt copies are counted on both, and once when each model has one card)
        assert_eq!(copying_cards(&cfg), 2);
        let mut single = cfg.clone();
        for m in &cfg.models {
            match single.per_model.iter_mut().find(|(k, _)| *k == m.id) {
                Some((_, o)) => o.cards = Some("01:00.0".into()),
                None => single.per_model.push((m.id.clone(), ModelRunOptions { cards: Some("01:00.0".into()), ..Default::default() })),
            }
        }
        assert_eq!(copying_cards(&single), 1);
        // (the kept buffers and the first copies are both in the plan, on every card)
        let one = crate::engine::direct_host::KEPT_BYTES
            + crate::engine::qwen3::host_tier::first_copies_bytes();
        assert_eq!((CopyMemory::of(&single).bytes(), CopyMemory::of(&cfg).bytes()), (one, 2 * one));
        let mut emb_cfg = cfg.clone();
        emb_cfg.embeddings = true;
        let emb_err = check_model_cards(&emb_cfg, "gemma", &spec).unwrap_err();
        assert!(emb_err.contains("an embedding model runs on one card"), "{emb_err}");
        emb_cfg.per_model.iter_mut().find(|(k, _)| k == "gemma").unwrap().1.cards =
            Some("01:00.0".into());
        assert_eq!(check_model_cards(&emb_cfg, "gemma", &spec).unwrap().3, 1);

        let mut empty_override = cfg.clone();
        empty_override.per_model.iter_mut().find(|(k, _)| k == "gemma").unwrap().1.cards =
            Some(String::new());
        assert!(cards_of(&empty_override, "gemma").unwrap_err().contains("empty"));
    }

    /// Qwen3 with every dense matrix in FP8 and no table of scales, which a start measures first.
    fn first_fp8(cfg: &mut ServerConfig, id: &str) {
        cfg.per_model.push((id.into(), ModelRunOptions {
            precision: Some(crate::engine::fp8_graph::WeightPrecision::Fp8All),
            ..Default::default()
        }));
    }

    fn engine_of(cfg: &ServerConfig, id: &str) -> crate::engine::EngineConfig {
        let dir = &cfg.models.iter().find(|m| m.id == id).unwrap().dir;
        crate::server::engine_config_of(cfg, id, dir, crate::server::served_max_ctx(cfg, id, dir)).0
    }

    /// A model whose scales are still to be measured is planned as it is loaded behind that: its saved context and
    /// formats stay, and one that is too large for the card is refused.
    #[test]
    fn a_first_fp8_load_is_planned_in_full_and_keeps_its_context() {
        use crate::engine::first_scales::{needed, table_to_make};
        use crate::server::registry::{add_with_capacity, restore_from_with_capacity};
        if alone_with(&[(ALONE_KEY, "fp8-plan")]).is_some() {
            return;
        }
        let (_root, reg, q3_dir, _mg_dir, q3_h6, _common_h6, mut cfg) = direct_site("first-fp8");
        first_fp8(&mut cfg, "fp8");
        let ids = ["first".to_string()];
        let of = || Selection::from_owners(&q3_owner(&ids, q3_h6.clone()), DirectDefaults::default(), None, None);
        let card = crate::engine::direct_hbm::TEST_CARD_BYTES;
        let line = add_line("fp8", &q3_dir, 8192);
        let kept = |cache: &str| format!(
            "{line}\n{{\"context\":16384,\"id\":\"fp8\"}}\n{{\"formats\":{{\"weights\":\"fp8\",\"keys\":\"{cache}\",\"values\":\"fp8\",\"drafter\":\"none\",\"draft\":null}},\"id\":\"fp8\"}}\n"
        );
        publish(&reg, "active", &kept("fp8")).unwrap();
        let mut sel = of();
        let mut restored = cfg.clone();
        assert_eq!(restore_from_with(&mut restored, &reg, Some(&mut sel)), Ok(false));
        assert!(needed(&engine_of(&restored, "fp8")), "the fixture must be a first load");
        assert_eq!((ids_of(&restored), ctx_of(&restored, "fp8")), (vec!["first", "fp8"], Some(16384)));
        let own = &restored.per_model.iter().find(|(k, _)| k == "fp8").unwrap().1;
        assert_eq!((own.kv_dtype, own.formats_lost.as_deref()), (Some(crate::decisions::KvDtype::KvFp8), None));

        // the plan is the one that the measured table gives, and it is weighed against the card
        let bytes = |cfg: &ServerConfig| {
            let _scope = crate::server::direct::scope_selection(&sel);
            crate::server::direct::plan(&mut cfg.clone(), "fp8", None).unwrap().unwrap().bytes
        };
        let before = bytes(&restored);
        let request = json::parse_json(&line).unwrap();
        let small = before / 2;
        for (room, fits) in [(card, true), (small, false)] {
            let got = add_with_capacity(&mut cfg.clone(), &reg, &request, Some(&mut of()), true, &|_, _| Ok(Some(room)));
            assert_eq!(got.is_ok(), fits, "{got:?}");
            assert!(got.err().is_none_or(|e| e.contains("card memory") || e.contains("does not fit")));
        }
        publish(&reg, "pending", &kept("bf16")).unwrap();
        assert!(restore_from_with_capacity(&mut cfg.clone(), &reg, Some(&mut of()), &|_, _| Ok(Some(small))).is_err());

        // a server that gets its card from a queue measures nothing, so there the table is missing
        let mut queued = cfg.clone();
        queued.card_queue = Some(crate::server::card_queue::tests::test_config(&_root.0));
        let err = add_with(&mut queued, &reg, &request, Some(&mut of()), true).unwrap_err();
        assert!(err.contains("activation-scale table"), "{err}");

        let table = table_to_make(&engine_of(&restored, "fp8")).unwrap();
        let sites: String = (0..36).flat_map(|l| ["h", "core", "h2", "m"].map(|s| format!("L{l}_{s} 2 30.0 1.0\n"))).collect();
        fs::create_dir_all(table.parent().unwrap()).unwrap();
        fs::write(&table, sites).unwrap();
        assert!(!needed(&engine_of(&restored, "fp8")));
        assert_eq!(bytes(&restored), before);
    }

    /// At a start no scale table is measured before every alias has a route, the card was read and the model fits.
    #[test]
    fn a_start_plans_every_route_before_it_measures_scales() {
        use crate::server::direct::measure_first;
        use std::cell::{Cell, RefCell};
        if alone_with(&[(ALONE_KEY, "fp8-start")]).is_some() {
            return;
        }
        let (root, _reg, q3_dir, _mg_dir, q3_h6, common_h6, mut cfg) = direct_site("measure-first");
        first_fp8(&mut cfg, "fp8");
        cfg.models.push(ModelSpecEntry { id: "fp8".into(), dir: q3_dir });
        cfg.per_model[1].1.max_ctx = Some(8192);
        // (lanes of Qwen4 without a profile ask the firmware)
        cfg.models.push(ModelSpecEntry { id: "lanes".into(), dir: root.0.join("models/q4") });
        cfg.per_model.push(("lanes".into(), ModelRunOptions { max_ctx: Some(16384), parallel: Some(2), ..Default::default() }));
        let (q3, q4) = (["first".to_string(), "fp8".to_string()], ["lanes".to_string()]);
        let mut owners = q3_owner(&q3, q3_h6);
        owners[1] = Some(DirectAliases { ids: &q4, h6: common_h6, profile: None });
        crate::server::direct::prepare(&mut cfg, owners.each_ref().map(Option::as_ref)).unwrap();
        assert!(crate::engine::first_scales::needed(&engine_of(&cfg, "fp8")));

        let card = crate::engine::direct_hbm::TEST_CARD_BYTES;
        let (steps, measured) = (RefCell::new(Vec::new()), Cell::new(0));
        let ready = Ok::<(), String>(());
        let on = |cfg: &ServerConfig, lanes: Result<(), String>, images: Result<(), String>, room: Result<Option<u64>, String>| {
            steps.borrow_mut().clear();
            measured.set(0);
            measure_first(cfg, &owners, [None, None], &|| { steps.borrow_mut().push("firmware"); lanes.clone() },
                &|_, _| { steps.borrow_mut().push("images"); images.clone() },
                &|_, _| {
                    if steps.borrow().last() != Some(&"card") {
                        steps.borrow_mut().push("card");
                    }
                    room.clone()
                },
                &|_, _, _, shared| {
                    steps.borrow_mut().push("measure");
                    measured.set(measured.get() + 1);
                    if shared { Err("by hand".into()) } else { Ok(()) }
                })
        };
        let run = |cfg: &ServerConfig, lanes, room| on(cfg, lanes, ready.clone(), room);
        assert!(run(&cfg, Ok(()), Ok(Some(card))).unwrap().is_empty());
        assert_eq!(*steps.borrow(), ["card", "firmware", "images", "measure"]);
        let e = on(&cfg, Ok(()), Err("foreign images".into()), Ok(Some(card))).unwrap_err();
        assert!(e.contains("fp8") && e.contains("foreign images"), "{e}");
        assert_eq!(measured.get(), 0);
        assert!(run(&cfg, Err("bad firmware".into()), Ok(Some(card))).unwrap_err().contains("bad firmware"));
        assert_eq!(measured.get(), 0);
        assert!(run(&cfg, Ok(()), Err("8 cards".into())).unwrap_err().contains("8 cards"));
        assert_eq!(measured.get(), 0);
        // another alias with an option no start takes
        let mut wrong = cfg.clone();
        wrong.per_model[0].1.max_ctx = Some(2048);
        assert!(run(&wrong, Ok(()), Ok(Some(card))).is_err());
        assert_eq!(measured.get(), 0);
        // too large: nothing is measured, and the last plan can still refuse this model alone
        let left = run(&cfg, Ok(()), Ok(Some(4 << 30))).unwrap();
        assert_eq!((left.len(), measured.get()), (1, 0));
        let routes = crate::engine::fp8_pack::with_tables_to_come(left, || {
            crate::server::direct::planned_routes(&mut cfg.clone(), owners.clone(), [None, None], None, Some(4 << 30))
        }).unwrap();
        assert!(routes["fp8"].check_memory("fp8", Some(4 << 30)).is_err());
        // a queue hands out the card: only the hint how to measure by hand, before any plan
        let mut queued = cfg.clone();
        queued.card_queue = Some(crate::server::card_queue::tests::test_config(&root.0));
        assert!(run(&queued, Ok(()), Ok(Some(card))).unwrap_err().contains("by hand"));
        assert_eq!(*steps.borrow(), ["measure"]);
    }

    /// An FP8 alias without scales that names a missing PCI card is refused by per-alias capacity
    /// resolution with zero calibration calls; a valid PCI card passes that alias's own `cards` to
    /// the calibration callback.
    #[test]
    fn measure_first_refuses_missing_pci_card_before_measuring() {
        use crate::engine::direct_hbm::{with_test_probes, TestFixture, TEST_CARD_BYTES};
        use crate::engine::multi_card::pci::PciAddr;
        use crate::server::direct::measure_first;
        use std::cell::{Cell, RefCell};

        if alone_with(&[(ALONE_KEY, "fp8-pci-start")]).is_some() {
            return;
        }
        let (_root, _reg, q3_dir, _mg_dir, q3_h6, _common_h6, mut cfg) = direct_site("measure-first-pci");
        cfg.per_model[0].1.cards = Some("01:00.0".into());
        first_fp8(&mut cfg, "fp8");
        cfg.models.push(ModelSpecEntry { id: "fp8".into(), dir: q3_dir });
        cfg.per_model[1].1.max_ctx = Some(8192);
        cfg.per_model[1].1.cards = Some("09:00.0".into());

        let q3 = ["first".to_string(), "fp8".to_string()];
        let owners = q3_owner(&q3, q3_h6);
        crate::server::direct::prepare(&mut cfg, owners.each_ref().map(Option::as_ref)).unwrap();
        assert!(crate::engine::first_scales::needed(&engine_of(&cfg, "fp8")));

        let fixture = TestFixture::from_cards(
            &[("01:00.0", 0, Some(TEST_CARD_BYTES))],
            Err("this machine has 8 cards: name the control node in GAUDIUM_CARD_CONTROL".into()),
        );
        let measured = Cell::new(0usize);
        let seen_cards = RefCell::new(Vec::<Option<String>>::new());
        let miss = PciAddr::parse("09:00.0").unwrap().canonical();

        with_test_probes(fixture, || {
            let err = measure_first(
                &cfg,
                &owners,
                [None, None],
                &|| Ok(()),
                &|_, _| Ok(()),
                &crate::server::context::capacity_for,
                &|c, _, _, _| {
                    measured.set(measured.get() + 1);
                    seen_cards.borrow_mut().push(c.cards.clone());
                    Ok(())
                },
            )
            .unwrap_err();
            assert!(
                err.contains("fp8") && err.contains(&miss) && err.contains("not found"),
                "expected alias + missing PCI error, got: {err}"
            );
            assert_eq!(measured.get(), 0, "calibration must never run on a missing PCI card");

            // Switching fp8 to the present 96 GiB card runs calibration once with fp8's own cards.
            cfg.per_model[1].1.cards = Some("01:00.0".into());
            let left = measure_first(
                &cfg,
                &owners,
                [None, None],
                &|| Ok(()),
                &|_, _| Ok(()),
                &crate::server::context::capacity_for,
                &|c, _, _, _| {
                    measured.set(measured.get() + 1);
                    seen_cards.borrow_mut().push(c.cards.clone());
                    Ok(())
                },
            )
            .unwrap();
            assert!(left.is_empty());
            assert_eq!(measured.get(), 1);
            assert_eq!(*seen_cards.borrow(), vec![Some("01:00.0".to_string())]);
        });
    }

    /// The kept drafter of an entry counts only where the command line names no other and no own MTP head; a
    /// drafter that is used is checked wherever it was named.
    #[test]
    fn a_kept_drafter_that_is_replaced_may_be_gone() {
        let (root, reg, q3_dir, _mg_dir, q3_h6, common_h6, cfg) = direct_site("replaced-draft");
        let spine = root.0.join("spine");
        write_dspine(&spine);
        let gone = root.0.join("models/gone");
        let line = |id: &str, dir: &Path| add_line(id, dir, 8192).replace(r#""draft":"""#, &format!(r#""draft":"{}""#, gone.display()));
        let ids = ["first".to_string()];
        let of = || Selection::from_owners(&q3_owner(&ids, q3_h6.clone()), DirectDefaults { h6: Some(common_h6.clone()), ..Default::default() }, None, None);
        let restore = |id: &str, dir: &Path, own: Option<ModelRunOptions>| {
            publish(&reg, "active", &format!("{}\n", line(id, dir))).unwrap();
            let mut c = cfg.clone();
            c.per_model.extend(own.map(|o| (id.to_string(), o)));
            assert_eq!(restore_from_with(&mut c, &reg, Some(&mut of())), Ok(false));
            c.models.iter().any(|m| m.id == id).then(|| c.per_model.iter().find(|(k, _)| k == id).unwrap().1.clone())
        };
        let draft = |d: &Path| Some(ModelRunOptions { draft_model: Some(d.into()), ..Default::default() });
        assert!(restore("q3-b", &q3_dir, None).is_none(), "the drafter it would use is gone");
        assert_eq!(restore("q3-b", &q3_dir, draft(&spine)).unwrap().draft_model.as_ref(), Some(&spine));
        assert!(restore("q3-b", &q3_dir, draft(&gone)).is_none());
        assert!(restore("q3-b", &q3_dir, draft(&q3_dir)).is_none(), "a model is not its own drafter");
        let nano = root.0.join("models/nano");
        write_nano_checkpoint(&nano);
        for own in [ModelRunOptions { own_mtp: true, ..Default::default() }, ModelRunOptions { draft_model: Some("off".into()), ..Default::default() }] {
            let own = ModelRunOptions { cards: Some("01:00.0".into()), ..own };
            assert!(restore("nano", &nano, Some(own.clone())).is_some(), "{:?}", own.draft_model);
        }
        // a new request is kept for later starts, so its own drafter must be there, and an invalid
        // effective CLI drafter override is also refused on live registration
        let mut c = cfg.clone();
        c.per_model.push(("q3-b".into(), draft(&spine).unwrap()));
        let request = json::parse_json(&line("q3-b", &q3_dir)).unwrap();
        assert!(add_with(&mut c, &reg, &request, Some(&mut of()), true).unwrap_err().contains("does not exist"));
        let mut c_bad_cli = cfg.clone();
        c_bad_cli.per_model.push(("q3-b".into(), draft(&gone).unwrap()));
        let empty_draft_req = json::parse_json(&add_line("q3-b", &q3_dir, 8192)).unwrap();
        assert!(add_with(&mut c_bad_cli, &reg, &empty_draft_req, Some(&mut of()), true).unwrap_err().contains("names no separate drafter"));
        // pending trial restore with missing saved draft still succeeds when CLI drafter supersedes
        publish(&reg, "active", "").unwrap();
        publish(&reg, "pending", &format!("{}\n", line("q3-b", &q3_dir))).unwrap();
        let mut c_trial = cfg;
        c_trial.per_model.push(("q3-b".into(), draft(&spine).unwrap()));
        assert_eq!(restore_from_with(&mut c_trial, &reg, Some(&mut of())), Ok(true));
    }

    /// The formats sent with a new model are kept with it and come back at the start, or refuse it.
    #[test]
    fn a_new_model_is_kept_with_the_formats_sent_with_it() {
        use crate::server::registry::{register, register_with_capacity};
        if alone_with(&[(ALONE_KEY, "register-formats")]).is_some() {
            return;
        }
        let (_root, reg, q3_dir, _mg_dir, q3_h6, _common_h6, cfg) = direct_site("register-formats");
        let ids = ["first".to_string()];
        let of = || Selection::from_owners(&q3_owner(&ids, q3_h6.clone()), DirectDefaults::default(), None, None);
        let formats = |weights: &str, drafter: &str| format!(r#"{{"weights":"{weights}","keys":"bf16","values":"bf16","drafter":"{drafter}","draft":null}}"#);
        let ask = |formats: &str| {
            let v = json::parse_json(&add_line("new", &q3_dir, 8192).replace("}", &format!(",\"formats\":{formats}}}"))).unwrap();
            register(&cfg, &reg, &v, Some(&mut of()), v.get("formats"), &[], &|| Ok(()))
        };
        let lines = ask(&formats("fp8", "none")).unwrap();
        assert_eq!(lines.lines().count(), 2, "{lines}");
        publish(&reg, "pending", &format!("{lines}\n")).unwrap();
        let mut restored = cfg.clone();
        assert_eq!(restore_from_with(&mut restored, &reg, Some(&mut of())), Ok(true));
        let own = &restored.per_model.iter().find(|(k, _)| k == "new").unwrap().1;
        assert_eq!(own.precision, Some(crate::engine::fp8_graph::WeightPrecision::Fp8All));
        assert_eq!(own.kv_fp8_values, Some(false), "the whole choice, not only its weights");
        // the formats it has anyway need no line
        assert_eq!(ask(&formats("bf16", "none")).unwrap().lines().count(), 1);
        for bad in [formats("fp4", "none"), formats("bf16", "/nowhere"), formats("fp8", "own"), "[]".into()] {
            assert!(ask(&bad).is_err(), "{bad}");
        }
        // Ambiguous multi-card capacity reports format and preflight errors first, still fails
        // closed on valid formats, and never leaks `several_models` policy on speculative registration.
        let ambiguous = "this machine has 8 cards: name the control node in GAUDIUM_CARD_CONTROL";
        let err_cap = |_: &ServerConfig, _: &str| -> Result<Option<u64>, String> { Err(ambiguous.into()) };
        crate::nic::options::planned_apart(|| {
            crate::nic::options::set_several_models(false);
            let k8v4 = r#"{"weights":"fp8","keys":"fp8","values":"int4","drafter":"none","draft":null}"#;
            let bad_v = json::parse_json(&add_line("new", &q3_dir, 8192).replace("}", &format!(",\"formats\":{k8v4}}}"))).unwrap();
            let err_bad = register_with_capacity(&cfg, &reg, &bad_v, Some(&mut of()), bad_v.get("formats"), &[], &|| Ok(()), &err_cap).unwrap_err();
            assert!(!err_bad.contains(ambiguous), "format refusal must precede ambiguous capacity: {err_bad}");
            assert!(!crate::nic::options::several_models());

            let ok_v = json::parse_json(&add_line("new", &q3_dir, 8192).replace("}", &format!(",\"formats\":{}}}", formats("fp8", "none")))).unwrap();
            let err_cap_res = register_with_capacity(&cfg, &reg, &ok_v, Some(&mut of()), ok_v.get("formats"), &[], &|| Ok(()), &err_cap).unwrap_err();
            assert!(err_cap_res.contains(ambiguous), "{err_cap_res}");
            assert!(!crate::nic::options::several_models());
        });
        // without a Direct owner there is nothing to choose formats of
        let mut mock = cfg.clone();
        mock.mock_engine = Some(0.0);
        let v = json::parse_json(&add_line("new", &q3_dir, 8192)).unwrap();
        let chosen = json::parse_json(&formats("fp8", "none")).unwrap();
        assert!(register(&mock, &reg, &v, None, Some(&chosen), &[], &|| Ok(())).unwrap_err().contains("Direct model"));
    }

    /// Startup catalog collection (`formats::collect_served` / `formats::each`) propagates the
    /// thread-local scoped Direct selection to its worker threads, preserves nested scopes and
    /// concurrent thread isolation, and rolls back cleanly without latching global `SELECTION`
    /// or `SERVED` when `run_routed_server` fails.
    #[test]
    fn scoped_catalog_collection_propagates_selection_across_workers_nested_scopes_and_failed_startup() {
        let (root, _reg, q3_dir, _mg_dir, q3_h6, common_h6, mut base) = direct_site("catalog-scope");
        let q4_dir = root.0.join("models/q4");
        base.kernels_dir = PathBuf::new();
        base.vision = false;
        base.parallel = 1;
        base.models = vec![
            ModelSpecEntry { id: "cat-q3".into(), dir: q3_dir.clone() },
            ModelSpecEntry { id: "cat-q4".into(), dir: q4_dir.clone() },
        ];
        base.per_model = vec![
            ("cat-q3".into(), ModelRunOptions { max_ctx: Some(4096), parallel: Some(1), ..Default::default() }),
            ("cat-q4".into(), ModelRunOptions { max_ctx: Some(8192), parallel: Some(2), ..Default::default() }),
        ];

        let q3_ids = ["cat-q3".to_string()];
        let q4_ids = ["cat-q4".to_string()];
        let owners_both = [
            Some(DirectAliases { ids: &q3_ids, h6: q3_h6.clone(), profile: None }),
            Some(DirectAliases { ids: &q4_ids, h6: common_h6.clone(), profile: None }),
            None, None, None, None,
        ];
        let owners_q3 = [
            Some(DirectAliases { ids: &q3_ids, h6: q3_h6.clone(), profile: None }),
            None, None, None, None, None,
        ];
        let owners_q4 = [
            None,
            Some(DirectAliases { ids: &q4_ids, h6: common_h6.clone(), profile: None }),
            None, None, None, None,
        ];
        let sel_both = Selection::from_owners(&owners_both, DirectDefaults::default(), None, None);
        let sel_q3 = Selection::from_owners(&owners_q3, DirectDefaults::default(), None, None);
        let sel_q4 = Selection::from_owners(&owners_q4, DirectDefaults::default(), None, None);

        let check_catalog_entry = |cfg: &ServerConfig, served: &HashMap<String, (crate::server::formats::Choice, Option<crate::engine::load_formats::Kind>)>, id: &str| {
            let entry = served.get(id).unwrap_or_else(|| panic!("missing served formats for {id}"));
            let fields = crate::server::formats::catalog_with(cfg, id, Some(entry));
            let parsed = json::parse_json(&format!("{{{fields}}}")).unwrap();
            assert!(
                !matches!(parsed.get("formats"), None | Some(JsonValue::Null)),
                "{id} catalog formats must not be null: {fields}"
            );
            assert!(
                parsed.get("formatsLabel").and_then(JsonValue::as_str).is_some_and(|s| !s.is_empty()),
                "{id} catalog formatsLabel must be a non-empty string: {fields}"
            );
        };

        // 1. Scoped selection on startup thread propagates into `formats::each` worker threads
        // for both aliases, with nested scopes restoring the outer scope on drop.
        {
            let _outer = crate::server::direct::scope_selection(&sel_both);
            let both = crate::server::formats::collect_served(&base);
            assert_eq!(both.len(), 2, "both Direct aliases must resolve through worker threads");
            check_catalog_entry(&base, &both, "cat-q3");
            check_catalog_entry(&base, &both, "cat-q4");

            {
                let _inner = crate::server::direct::scope_selection(&sel_q4);
                let only_q4 = crate::server::formats::collect_served(&base);
                assert!(only_q4.contains_key("cat-q4") && !only_q4.contains_key("cat-q3"));
                check_catalog_entry(&base, &only_q4, "cat-q4");
            }

            let restored_outer = crate::server::formats::collect_served(&base);
            assert!(restored_outer.contains_key("cat-q3") && restored_outer.contains_key("cat-q4"));
        }
        assert!(
            crate::server::direct::scoped_selection_snapshot().is_none(),
            "dropping nested guards must clear thread-local scoped selection"
        );

        // 2. Concurrent threads with distinct scoped selections isolate their spawned workers
        // across `formats::each` without cross-talk or mutating process-wide `SELECTION`.
        let barrier = std::sync::Barrier::new(4);
        std::thread::scope(|scope| {
            for (sel, expected, absent) in [
                (&sel_q3, "cat-q3", "cat-q4"),
                (&sel_q4, "cat-q4", "cat-q3"),
                (&sel_q3, "cat-q3", "cat-q4"),
                (&sel_q4, "cat-q4", "cat-q3"),
            ] {
                let base = &base;
                let barrier = &barrier;
                scope.spawn(move || {
                    let _guard = crate::server::direct::scope_selection(sel);
                    for _ in 0..3 {
                        barrier.wait();
                        let got = crate::server::formats::collect_served(base);
                        assert!(
                            got.contains_key(expected) && !got.contains_key(absent),
                            "worker saw wrong scoped selection: expected {expected}, absent {absent}, got {:?}",
                            got.keys().collect::<Vec<_>>()
                        );
                        check_catalog_entry(base, &got, expected);
                    }
                });
            }
        });

        // 3. Failed `run_routed_server` startup (failing at `planned_routes` after entering
        // `_startup_selection`) restores any outer thread-local scope and never latches
        // `SELECTION` or `SERVED` with the failed alias.
        let mut fail_cfg = base;
        fail_cfg.mock_engine = Some(100.0);
        fail_cfg.models = vec![ModelSpecEntry { id: "failed-startup-q3".into(), dir: q3_dir }];
        fail_cfg.per_model = vec![(
            "failed-startup-q3".into(),
            ModelRunOptions { max_ctx: Some(2048), parallel: Some(1), ..Default::default() },
        )];
        let fail_ids = ["failed-startup-q3".to_string()];
        let fail_owners = [
            Some(DirectAliases { ids: &fail_ids, h6: q3_h6, profile: None }),
            None, None, None, None, None,
        ];
        {
            let _outer = crate::server::direct::scope_selection(&sel_q3);
            let err = crate::server::run_routed_server(fail_cfg, fail_owners, None, None).unwrap_err();
            assert!(err.contains("multiple of 4096"), "{err}");
            assert_eq!(
                crate::server::direct::family_of("cat-q3"),
                Some(ModelFamily::Qwen35Dense),
                "outer thread-local scope must survive failed startup"
            );
            assert_eq!(crate::server::direct::family_of("failed-startup-q3"), None);
        }
        assert!(crate::server::direct::scoped_selection_snapshot().is_none());
        assert_eq!(crate::server::direct::family_of("failed-startup-q3"), None);
        assert!(
            crate::server::formats::served("failed-startup-q3").is_none(),
            "failed startup must not latch SERVED"
        );
    }

    /// An unusable default (first-load Qwen3.8 with `Fp8All`, no scale table, and a card queue)
    /// must not block an explicit supported BF16 registration or discard an accepted alias with
    /// a saved BF16 choice and saved context on restore, and capacity probing must only run on
    /// the effective BF16 selection (never before fast format rejections or on the unusable default).
    #[test]
    fn an_unusable_default_never_blocks_a_supported_explicit_or_saved_load() {
        use crate::engine::direct_hbm::TEST_CARD_BYTES;
        use crate::engine::first_scales::needed;
        use crate::engine::fp8_graph::WeightPrecision;
        use crate::server::registry::{register_with_capacity, restore_from_with_capacity};
        use std::cell::Cell;
        if alone_with(&[(ALONE_KEY, "unusable-default")]).is_some() {
            return;
        }
        let (root, reg, _q3_dir, _mg_dir, q3_h6, _common_h6, mut cfg) = direct_site("unusable-default");
        let q38_dir = root.0.join("models/q38");
        write_checkpoint(&q38_dir, &super::super::holo4_tests::config(false));
        cfg.card_queue = Some(crate::server::card_queue::tests::test_config(&root.0));
        first_fp8(&mut cfg, "q38");
        let mut probe_cfg = crate::engine::EngineConfig::new(q38_dir.clone(), PathBuf::new());
        probe_cfg.precision = WeightPrecision::Fp8All;
        assert!(needed(&probe_cfg), "fixture must require a missing scale table for its FP8 default");

        let ids = ["first".to_string()];
        let of = || Selection::from_owners(&q3_owner(&ids, q3_h6.clone()), DirectDefaults::default(), None, None);
        let base_line = add_line("q38", &q38_dir, 8192);
        let bf16 = r#"{"weights":"bf16","keys":"bf16","values":"bf16","drafter":"none","draft":null}"#;
        let fp8 = r#"{"weights":"fp8","keys":"bf16","values":"bf16","drafter":"none","draft":null}"#;

        // Without overriding the unusable default, queued FP8 is still refused.
        let plain_req = json::parse_json(&base_line).unwrap();
        assert!(add_with(&mut cfg.clone(), &reg, &plain_req, Some(&mut of()), true).unwrap_err().contains("activation-scale table"));
        // Explicit FP8 under the queue is refused before probing card capacity.
        let fp8_probes = Cell::new(0usize);
        let fp8_req = json::parse_json(&base_line.replace('}', &format!(",\"formats\":{fp8}}}"))).unwrap();
        let fp8_err = register_with_capacity(
            &cfg,
            &reg,
            &fp8_req,
            Some(&mut of()),
            fp8_req.get("formats"),
            &[],
            &|| Ok(()),
            &|_, _| {
                fp8_probes.set(fp8_probes.get() + 1);
                Ok(Some(TEST_CARD_BYTES))
            },
        )
        .unwrap_err();
        assert!(fp8_err.contains("table of scales") || fp8_err.contains("activation-scale table"), "{fp8_err}");
        assert_eq!(fp8_probes.get(), 0, "missing scale table must reject before probing capacity");

        // Explicit BF16 weights + BF16 K/V overrides the unusable default, probes capacity ONLY
        // on the effective BF16 configuration, and persists both lines.
        let bf16_probes = Cell::new(0usize);
        let bf16_req = json::parse_json(&base_line.replace('}', &format!(",\"formats\":{bf16}}}"))).unwrap();
        let lines = register_with_capacity(
            &cfg,
            &reg,
            &bf16_req,
            Some(&mut of()),
            bf16_req.get("formats"),
            &[],
            &|| Ok(()),
            &|seen, _| {
                bf16_probes.set(bf16_probes.get() + 1);
                let own = &seen.per_model.iter().find(|(k, _)| k == "q38").unwrap().1;
                assert_eq!(own.precision, Some(WeightPrecision::Bf16), "capacity spy must see effective BF16 weights");
                assert_eq!(own.kv_dtype, Some(crate::decisions::KvDtype::KvBf16), "capacity spy must see effective BF16 KV");
                Ok(Some(TEST_CARD_BYTES))
            },
        )
        .unwrap();
        assert_eq!(bf16_probes.get(), 1);
        assert_eq!(lines.lines().count(), 2, "must persist explicit BF16 choice over unusable default: {lines}");

        // Active restore with that BF16 choice and a valid saved context preserves the accepted alias
        // and only probes capacity on the effective BF16 + saved-context configuration.
        let active_with_ctx = format!("{lines}\n{{\"context\":16384,\"id\":\"q38\"}}\n");
        publish(&reg, "active", &active_with_ctx).unwrap();
        let restore_probes = Cell::new(0usize);
        let mut restored = cfg.clone();
        let mut sel = of();
        assert_eq!(
            restore_from_with_capacity(&mut restored, &reg, Some(&mut sel), &|seen, _| {
                restore_probes.set(restore_probes.get() + 1);
                let own = &seen.per_model.iter().find(|(k, _)| k == "q38").unwrap().1;
                assert_eq!(own.precision, Some(WeightPrecision::Bf16));
                assert_eq!(own.kv_dtype, Some(crate::decisions::KvDtype::KvBf16));
                assert_eq!(own.max_ctx, Some(16384));
                Ok(Some(TEST_CARD_BYTES))
            }),
            Ok(false)
        );
        assert_eq!(restore_probes.get(), 1);
        assert_eq!(ids_of(&restored), ["first", "q38"]);
        assert_eq!(ctx_of(&restored, "q38"), Some(16384));
        assert!(sel.owner_for("q38").is_some());
        let own = &restored.per_model.iter().find(|(k, _)| k == "q38").unwrap().1;
        assert_eq!(own.precision, Some(WeightPrecision::Bf16));
        assert_eq!(own.kv_dtype, Some(crate::decisions::KvDtype::KvBf16));
        assert_eq!(own.formats_lost, None);

        // Even with a stale saved context (0), the valid saved BF16 choice still keeps the accepted alias.
        let stale_ctx_active = format!("{lines}\n{{\"context\":0,\"id\":\"q38\"}}\n");
        publish(&reg, "active", &stale_ctx_active).unwrap();
        let mut restored2 = cfg;
        let mut sel2 = of();
        assert_eq!(restore_from_with(&mut restored2, &reg, Some(&mut sel2)), Ok(false));
        assert_eq!(ids_of(&restored2), ["first", "q38"]);
        assert_eq!(ctx_of(&restored2, "q38"), Some(8192));
        let own2 = &restored2.per_model.iter().find(|(k, _)| k == "q38").unwrap().1;
        assert_eq!(own2.precision, Some(WeightPrecision::Bf16));
        assert_eq!(own2.formats_lost, None);
    }

    /// First-load FP8 preflight must validate the one-lane BF16 calibration load against card
    /// capacity in addition to the provisional FP8 serving plan, refusing when capacity sits
    /// between them without invoking the calibration callback.
    #[test]
    fn first_load_preflight_checks_the_bf16_calibration_plan_before_accepting_or_calibrating() {
        use crate::engine::direct_hbm::{limit_of, SCAL_OVERHEAD, TEST_CARD_BYTES};
        use crate::engine::first_scales::{needed, table_to_make};
        use crate::engine::fp8_graph::WeightPrecision;
        use crate::server::direct::measure_first;
        use crate::server::registry::{add_with_capacity, restore_from_with_capacity};
        use std::cell::Cell;
        if alone_with(&[
            (ALONE_KEY, "gemma-cal-plan"),
            (crate::engine::multi_card::seat::LAUNCH, "card-launch --only {pci} --"),
        ])
        .is_some()
        {
            return;
        }
        let (root, reg, _q3_dir, _mg_dir, q3_h6, common_h6, mut cfg) = direct_site("gemma-cal-plan");
        let gemma_dir = root.0.join("models/gemma-fp8");
        let gemma_cfg = crate::engine::gemma4::tests::b31_config()
            .replacen(r#""vocab_size""#, r#""max_position_embeddings": 262144, "vocab_size""#, 1);
        write_checkpoint(&gemma_dir, &gemma_cfg);
        cfg.per_model.push((
            "gemma".into(),
            ModelRunOptions {
                precision: Some(WeightPrecision::Fp8),
                max_ctx: Some(8192),
                parallel: Some(1),
                ..Default::default()
            },
        ));
        let mut cal_cfg = crate::engine::EngineConfig::new(gemma_dir.clone(), PathBuf::new());
        cal_cfg.precision = WeightPrecision::Bf16;
        cal_cfg.fp8_calibrate = true;
        cal_cfg.prefix_slots = 0;
        let bf16_cal_bytes = crate::engine::gemma4::direct::calibration_bytes(&cal_cfg, None).unwrap();

        let ids = ["first".to_string()];
        let g4_ids = ["gemma".to_string()];
        let defaults = DirectDefaults { h6: Some(common_h6.clone()), ..Default::default() };
        let of = || Selection::from_owners(&q3_owner(&ids, q3_h6.clone()), defaults.clone(), None, None);

        let mut startup_cfg = cfg.clone();
        startup_cfg.models.push(ModelSpecEntry { id: "gemma".into(), dir: gemma_dir.clone() });
        let mut owners = q3_owner(&ids, q3_h6.clone());
        owners[3] = Some(DirectAliases { ids: &g4_ids, h6: common_h6, profile: None });
        crate::server::direct::prepare(&mut startup_cfg, owners.each_ref().map(Option::as_ref)).unwrap();
        let gemma_engine = engine_of(&startup_cfg, "gemma");
        assert!(needed(&gemma_engine), "Gemma 4 fixture must require first-load FP8 calibration");

        let fp8_bytes = {
            let sel = Selection::from_owners(&owners, defaults.clone(), None, None);
            let _scope = crate::server::direct::scope_selection(&sel);
            crate::server::direct::plan(&mut startup_cfg.clone(), "gemma", None).unwrap().unwrap().bytes
        };
        assert!(
            bf16_cal_bytes > fp8_bytes + (1 << 30),
            "expected BF16 calibration ({bf16_cal_bytes}) to exceed FP8 serving ({fp8_bytes})"
        );
        // Inject a capacity strictly between the provisional FP8 serving plan and the BF16 calibration plan.
        let mid_usable = fp8_bytes + (bf16_cal_bytes - fp8_bytes) / 2;
        let mid_card = mid_usable + SCAL_OVERHEAD;
        assert!(fp8_bytes < limit_of(mid_card) && limit_of(mid_card) < bf16_cal_bytes);

        let measured = Cell::new(0);
        let run_measure = |room: u64| {
            measured.set(0);
            measure_first(
                &startup_cfg,
                &owners,
                [None, None],
                &|| Ok(()),
                &|_, _| Ok(()),
                &|_, _| Ok(Some(room)),
                &|_, _, _, _| {
                    measured.set(measured.get() + 1);
                    Ok(())
                },
            )
        };
        // Between FP8 serving and BF16 calibration: refuse before invoking the calibration callback.
        let err = run_measure(mid_card).unwrap_err();
        assert_eq!(measured.get(), 0, "calibration callback must not run when BF16 calibration cannot fit");
        assert!(err.contains("gemma") && err.contains("BF16"), "{err}");

        // Live registration and pending restore at `mid_card` also reject before publishing/accepting.
        let gemma_line = add_line("gemma", &gemma_dir, 8192);
        let gemma_req = json::parse_json(&gemma_line).unwrap();
        let add_err = add_with_capacity(&mut cfg.clone(), &reg, &gemma_req, Some(&mut of()), true, &|_, _| Ok(Some(mid_card))).unwrap_err();
        assert!(add_err.contains("BF16") || add_err.contains("HBM"), "{add_err}");

        publish(&reg, "active", "").unwrap();
        publish(&reg, "pending", &format!("{gemma_line}\n")).unwrap();
        let mut trial_cfg = cfg.clone();
        let mut trial_sel = of();
        let restore_err = restore_from_with_capacity(&mut trial_cfg, &reg, Some(&mut trial_sel), &|_, _| Ok(Some(mid_card))).unwrap_err();
        assert!(restore_err.contains("BF16") || restore_err.contains("HBM"), "{restore_err}");
        assert_eq!(ids_of(&trial_cfg), ["first"], "failed trial must preserve prior config");
        assert!(trial_sel.owner_for("gemma").is_none());

        // Above the BF16 calibration plan, `measure_first` proceeds to calibrate and preserves
        // any passed card selection (`engine.cards`) on the calibration callback.
        assert!(run_measure(TEST_CARD_BYTES).unwrap().is_empty());
        assert_eq!(measured.get(), 1);
        let mut pinned_cfg = startup_cfg.clone();
        pinned_cfg.per_model.iter_mut().find(|(k, _)| k == "gemma").unwrap().1.cards = Some("01:00.0".into());
        let seen_cards = std::cell::RefCell::new(None);
        assert!(measure_first(
            &pinned_cfg,
            &owners,
            [None, None],
            &|| Ok(()),
            &|_, _| Ok(()),
            &|_, _| Ok(Some(TEST_CARD_BYTES)),
            &|engine, _, _, _| {
                *seen_cards.borrow_mut() = engine.cards.clone();
                Ok(())
            },
        ).unwrap().is_empty());
        assert_eq!(seen_cards.into_inner().as_deref(), Some("01:00.0"));

        // Multi-replica placement with a full-size first card and `mid_card` second:
        // both replicas fit FP8 serving (min = mid_card), and standalone BF16 calibration runs on
        // the first card (`seat::program`), so admission and `measure_first` accept it; reversing
        // the replica order puts `mid_card` first and refuses BF16 calibration before measuring.
        {
            use crate::engine::direct_hbm::{with_test_probes, TestFixture};
            use crate::engine::multi_card::pci::PciAddr;
            let replica_fixture = TestFixture::from_cards(
                &[("01:00.0", 0, Some(TEST_CARD_BYTES)), ("02:00.0", 1, Some(mid_card))],
                Err("this machine has 8 cards: name the control node in GAUDIUM_CARD_CONTROL".into()),
            );
            with_test_probes(replica_fixture, || {
                let with_cards = |base: &ServerConfig, gemma_cards: &str| {
                    let mut c = base.clone();
                    c.per_model.iter_mut().find(|(k, _)| k == "first").unwrap().1.cards =
                        Some("01:00.0".into());
                    c.per_model.iter_mut().find(|(k, _)| k == "gemma").unwrap().1.cards =
                        Some(gemma_cards.into());
                    c
                };
                // Full-size first (`01:00.0`), `mid_card` second (`02:00.0`): accepted.
                let ok_startup = with_cards(&startup_cfg, "01:00.0,02:00.0");
                assert_eq!(crate::server::context::capacity_for(&ok_startup, "gemma"), Ok(Some(mid_card)));
                measured.set(0);
                assert!(measure_first(
                    &ok_startup,
                    &owners,
                    [None, None],
                    &|| Ok(()),
                    &|_, _| Ok(()),
                    &crate::server::context::capacity_for,
                    &|_, _, _, _| {
                        measured.set(measured.get() + 1);
                        Ok(())
                    },
                )
                .unwrap()
                .is_empty());
                assert_eq!(measured.get(), 1);

                let ok_reg_cfg = with_cards(&cfg, "01:00.0,02:00.0");
                add_with_capacity(
                    &mut ok_reg_cfg.clone(),
                    &reg,
                    &gemma_req,
                    Some(&mut of()),
                    true,
                    &crate::server::context::capacity_for,
                )
                .unwrap();
                publish(&reg, "active", "").unwrap();
                publish(&reg, "pending", &format!("{gemma_line}\n")).unwrap();
                assert_eq!(
                    restore_from_with_capacity(
                        &mut ok_reg_cfg.clone(),
                        &reg,
                        Some(&mut of()),
                        &crate::server::context::capacity_for,
                    ),
                    Ok(true)
                );

                // Reversed order (`mid_card` first, full-size second): calibration card cannot fit BF16.
                let rev_startup = with_cards(&startup_cfg, "02:00.0,01:00.0");
                measured.set(0);
                let rev_err = measure_first(
                    &rev_startup,
                    &owners,
                    [None, None],
                    &|| Ok(()),
                    &|_, _| Ok(()),
                    &crate::server::context::capacity_for,
                    &|_, _, _, _| {
                        measured.set(measured.get() + 1);
                        Ok(())
                    },
                )
                .unwrap_err();
                assert_eq!(measured.get(), 0, "must not calibrate when first card cannot fit BF16");
                assert!(rev_err.contains("gemma") && rev_err.contains("BF16"), "{rev_err}");

                let rev_reg_cfg = with_cards(&cfg, "02:00.0,01:00.0");
                let rev_add = add_with_capacity(
                    &mut rev_reg_cfg.clone(),
                    &reg,
                    &gemma_req,
                    Some(&mut of()),
                    true,
                    &crate::server::context::capacity_for,
                )
                .unwrap_err();
                assert!(rev_add.contains("BF16") || rev_add.contains("HBM"), "{rev_add}");

                // Missing first card fails closed without falling back to the second card.
                let miss_startup = with_cards(&startup_cfg, "09:00.0,01:00.0");
                let miss_pci = PciAddr::parse("09:00.0").unwrap().canonical();
                measured.set(0);
                let miss_err = measure_first(
                    &miss_startup,
                    &owners,
                    [None, None],
                    &|| Ok(()),
                    &|_, _| Ok(()),
                    &crate::server::context::capacity_for,
                    &|_, _, _, _| {
                        measured.set(measured.get() + 1);
                        Ok(())
                    },
                )
                .unwrap_err();
                assert_eq!(measured.get(), 0);
                assert!(miss_err.contains("gemma") && miss_err.contains(&miss_pci), "{miss_err}");
            });
        }

        // Cardless default host (`TestFixture::from_cards(&[], Ok(None))`, no named cards):
        // live `measure_first` refuses before invoking calibration, while offline planning with
        // optional `None` capacity still succeeds.
        {
            use crate::engine::direct_hbm::{with_test_probes, TestFixture};
            let cardless = TestFixture::from_cards(&[], Ok(None));
            with_test_probes(cardless, || {
                measured.set(0);
                let err = measure_first(
                    &startup_cfg,
                    &owners,
                    [None, None],
                    &|| Ok(()),
                    &|_, _| Ok(()),
                    &crate::server::context::capacity_for,
                    &|_, _, _, _| {
                        measured.set(measured.get() + 1);
                        Ok(())
                    },
                )
                .unwrap_err();
                assert_eq!(measured.get(), 0, "must never calibrate on a cardless default host");
                assert!(
                    err.contains("gemma") && err.contains("no card is on this machine"),
                    "expected alias + cardless error, got: {err}"
                );

                // Offline planning still accepts optional `None` capacity on the same cardless host.
                let sel = Selection::from_owners(&owners, defaults.clone(), None, None);
                let _scope = crate::server::direct::scope_selection(&sel);
                assert!(crate::server::direct::plan(&mut startup_cfg.clone(), "gemma", None).unwrap().is_ok());
            });
        }

        // Once the scale table exists on disk, `mid_card` accepts the FP8 serving load directly.
        let table = table_to_make(&gemma_engine).unwrap();
        let layers = crate::engine::model_spec(&gemma_dir).unwrap().n_layers;
        let sites: String = (0..layers).flat_map(|l| ["h", "core", "h2", "m"].map(|s| format!("L{l}_{s} 2 30.0 1.0\n"))).collect();
        fs::create_dir_all(table.parent().unwrap()).unwrap();
        fs::write(&table, sites).unwrap();
        assert!(!needed(&engine_of(&startup_cfg, "gemma")));
        assert!(add_with_capacity(&mut cfg.clone(), &reg, &gemma_req, Some(&mut of()), true, &|_, _| Ok(Some(mid_card))).is_ok());
        publish(&reg, "pending", &format!("{gemma_line}\n")).unwrap();
        assert_eq!(restore_from_with_capacity(&mut cfg, &reg, Some(&mut of()), &|_, _| Ok(Some(mid_card))), Ok(true));
    }

    /// An explicit drafter format (`formats.draft`) must match the format the engine resolves;
    /// requesting `fp8` for a BF16 Qwen3 + DSpine alias whose descriptor resolves to BF16 must
    /// be refused rather than silently rewritten or persisted.
    #[test]
    fn an_explicit_drafter_format_must_match_what_the_engine_resolves() {
        use crate::server::registry::register;
        if alone_with(&[(ALONE_KEY, "explicit-draft-fmt")]).is_some() {
            return;
        }
        let (root, reg, q3_dir, _mg_dir, q3_h6, _common_h6, cfg) = direct_site("explicit-draft-fmt");
        let spine = root.0.join("models/q3-dspine");
        write_dspine(&spine);
        let ids = ["first".to_string()];
        let of = || Selection::from_owners(&q3_owner(&ids, q3_h6.clone()), DirectDefaults::default(), None, None);

        let base_line = add_line("q3-spine", &q3_dir, 8192);
        let req_with = |draft_fmt: &str| {
            let formats = format!(
                r#"{{"weights":"bf16","keys":"bf16","values":"bf16","drafter":"{}","draft":"{draft_fmt}"}}"#,
                spine.display()
            );
            json::parse_json(&base_line.replace('}', &format!(",\"formats\":{formats}}}"))).unwrap()
        };

        // Explicit `draft: "fp8"` on BF16 Qwen3 + DSpine resolves to BF16 -> must refuse, never persist
        // (both when the drafter comes from `formats` and when it is also named in the base `draft` field).
        let bad_req = req_with("fp8");
        let err = register(&cfg, &reg, &bad_req, Some(&mut of()), bad_req.get("formats"), &[root.0.join("models")], &|| Ok(())).unwrap_err();
        assert!(err.contains("in BF16 only so far") || err.contains("The engine would load"), "{err}");

        let with_base_draft = base_line.replace(r#""draft":"""#, &format!(r#""draft":"{}""#, spine.display()));
        let bad_with_base_draft = json::parse_json(&with_base_draft.replace(
            '}',
            &format!(r#","formats":{{"weights":"bf16","keys":"bf16","values":"bf16","drafter":"{}","draft":"fp8"}}}}"#, spine.display()),
        )).unwrap();
        let err_base = register(&cfg, &reg, &bad_with_base_draft, Some(&mut of()), bad_with_base_draft.get("formats"), &[root.0.join("models")], &|| Ok(())).unwrap_err();
        assert!(err_base.contains("in BF16 only so far") || err_base.contains("The engine would load"), "{err_base}");

        let ok_with_base_draft = json::parse_json(&with_base_draft.replace(
            '}',
            &format!(r#","formats":{{"weights":"bf16","keys":"bf16","values":"bf16","drafter":"{}","draft":"bf16"}}}}"#, spine.display()),
        )).unwrap();
        let ok_base_lines = register(&cfg, &reg, &ok_with_base_draft, Some(&mut of()), ok_with_base_draft.get("formats"), &[root.0.join("models")], &|| Ok(())).unwrap();
        assert_eq!(ok_base_lines.lines().count(), 1, "matching default drafter format needs no extra line: {ok_base_lines}");

        // Restore of a pending trial containing mismatched `draft: "fp8"` must also reject and roll back.
        let bad_pending = format!(
            "{base_line}\n{{\"formats\":{{\"weights\":\"bf16\",\"keys\":\"bf16\",\"values\":\"bf16\",\"drafter\":\"{}\",\"draft\":\"fp8\"}},\"id\":\"q3-spine\"}}\n",
            spine.display()
        );
        publish(&reg, "active", "").unwrap();
        publish(&reg, "pending", &bad_pending).unwrap();
        let mut trial_cfg = cfg.clone();
        let mut trial_sel = of();
        let restore_err = restore_from_with(&mut trial_cfg, &reg, Some(&mut trial_sel)).unwrap_err();
        assert!(restore_err.contains("in BF16 only so far") || restore_err.contains("The engine would load"), "{restore_err}");
        assert_eq!(ids_of(&trial_cfg), ["first"]);
        assert!(trial_sel.owner_for("q3-spine").is_none());

        // Matching explicit `draft: "bf16"` is accepted, persisted, and restored cleanly.
        let ok_req = req_with("bf16");
        let lines = register(&cfg, &reg, &ok_req, Some(&mut of()), ok_req.get("formats"), &[root.0.join("models")], &|| Ok(())).unwrap();
        assert_eq!(lines.lines().count(), 2, "{lines}");
        assert!(lines.contains(r#""draft":"bf16""#), "{lines}");
        publish(&reg, "pending", &format!("{lines}\n")).unwrap();
        let mut restored = cfg;
        let mut sel = of();
        assert_eq!(restore_from_with(&mut restored, &reg, Some(&mut sel)), Ok(true));
        let own = &restored.per_model.iter().find(|(k, _)| k == "q3-spine").unwrap().1;
        assert_eq!(own.draft_model.as_deref(), Some(spine.as_path()));
        assert_eq!(own.formats_lost, None);
    }

    /// A first-load Gemma 4 FP8 server with `--observatory` and a valid serving `--direct-nic`
    /// profile must plan BF16 calibration under standalone child NIC options (neither observatory
    /// nor `--direct-nic`), never failing calibration preflight with "needs a staged NIC profile".
    #[test]
    fn first_load_gemma_calibration_preflight_ignores_serving_observatory_options() {
        use crate::engine::direct_hbm::{limit_of, SCAL_OVERHEAD, TEST_CARD_BYTES};
        use crate::engine::first_scales::needed;
        use crate::engine::fp8_graph::WeightPrecision;
        use crate::server::direct::measure_first_unpreflighted;
        use crate::server::registry::{add_with_capacity, restore_from_with_capacity};
        use std::cell::Cell;
        if alone_with(&[(ALONE_KEY, "gemma-cal-obs")]).is_some() {
            return;
        }
        crate::nic::options::configure(crate::nic::options::Options {
            observatory: true,
            ..Default::default()
        });
        assert!(crate::nic::options::get().observatory);

        let (root, reg, _q3_dir, _mg_dir, q3_h6, common_h6, mut cfg) = direct_site("gemma-cal-obs");
        let nic_profile = root.0.join("gemma-nic");
        fs::create_dir_all(&nic_profile).unwrap();
        let gemma_dir = root.0.join("models/gemma-fp8-obs");
        let gemma_cfg = crate::engine::gemma4::tests::b31_config()
            .replacen(r#""vocab_size""#, r#""max_position_embeddings": 262144, "vocab_size""#, 1);
        write_checkpoint(&gemma_dir, &gemma_cfg);
        cfg.per_model.push((
            "gemma".into(),
            ModelRunOptions {
                precision: Some(WeightPrecision::Fp8),
                max_ctx: Some(8192),
                parallel: Some(1),
                ..Default::default()
            },
        ));
        let mut cal_cfg = crate::engine::EngineConfig::new(gemma_dir.clone(), PathBuf::new());
        cal_cfg.precision = WeightPrecision::Bf16;
        cal_cfg.fp8_calibrate = true;
        cal_cfg.prefix_slots = 0;
        let bf16_cal_bytes = crate::engine::gemma4::direct::calibration_bytes(&cal_cfg, None).unwrap();

        let ids = ["first".to_string()];
        let g4_ids = ["gemma".to_string()];
        let defaults = DirectDefaults {
            h6: Some(common_h6.clone()),
            stock_nic: Some(nic_profile.clone()),
            ..Default::default()
        };
        let mut q3_owners = q3_owner(&ids, q3_h6.clone());
        q3_owners[0].as_mut().unwrap().profile = Some(nic_profile.clone());
        let of = || Selection::from_owners(&q3_owners, defaults.clone(), None, None);

        let mut startup_cfg = cfg.clone();
        startup_cfg.models.push(ModelSpecEntry { id: "gemma".into(), dir: gemma_dir.clone() });
        let mut owners = q3_owner(&ids, q3_h6);
        owners[0].as_mut().unwrap().profile = Some(nic_profile.clone());
        owners[3] = Some(DirectAliases {
            ids: &g4_ids,
            h6: common_h6,
            profile: Some(nic_profile),
        });
        crate::server::direct::prepare(&mut startup_cfg, owners.each_ref().map(Option::as_ref)).unwrap();
        assert!(needed(&engine_of(&startup_cfg, "gemma")));

        let fp8_bytes = {
            let sel = Selection::from_owners(&owners, defaults.clone(), None, None);
            let _scope = crate::server::direct::scope_selection(&sel);
            crate::server::direct::plan(&mut startup_cfg.clone(), "gemma", None).unwrap().unwrap().bytes
        };
        let mid_usable = fp8_bytes + (bf16_cal_bytes - fp8_bytes) / 2;
        let mid_card = mid_usable + SCAL_OVERHEAD;
        assert!(fp8_bytes < limit_of(mid_card) && limit_of(mid_card) < bf16_cal_bytes);

        let measured = Cell::new(0);
        let run_measure = |room: u64| {
            measured.set(0);
            measure_first_unpreflighted(
                &startup_cfg,
                &owners,
                [None, None],
                &|_, _| Ok(Some(room)),
                &|_, _, _, _| {
                    measured.set(measured.get() + 1);
                    Ok(())
                },
            )
        };

        // Full card with observatory + serving NIC profile: calibration preflight succeeds.
        assert!(run_measure(TEST_CARD_BYTES).unwrap().is_empty());
        assert_eq!(measured.get(), 1);
        let gemma_line = add_line("gemma", &gemma_dir, 8192);
        let gemma_req = json::parse_json(&gemma_line).unwrap();
        assert!(add_with_capacity(&mut cfg.clone(), &reg, &gemma_req, Some(&mut of()), true, &|_, _| Ok(Some(TEST_CARD_BYTES))).is_ok());

        // Mid card still fails specifically on BF16 calibration capacity (never on NIC profile).
        let mid_err = run_measure(mid_card).unwrap_err();
        assert_eq!(measured.get(), 0);
        assert!(mid_err.contains("BF16") && !mid_err.contains("staged NIC profile"), "{mid_err}");
        let add_mid_err = add_with_capacity(&mut cfg.clone(), &reg, &gemma_req, Some(&mut of()), true, &|_, _| Ok(Some(mid_card))).unwrap_err();
        assert!((add_mid_err.contains("BF16") || add_mid_err.contains("HBM")) && !add_mid_err.contains("staged NIC profile"), "{add_mid_err}");

        publish(&reg, "active", "").unwrap();
        publish(&reg, "pending", &format!("{gemma_line}\n")).unwrap();
        let mut ok_cfg = cfg.clone();
        let mut ok_sel = of();
        assert_eq!(restore_from_with_capacity(&mut ok_cfg, &reg, Some(&mut ok_sel), &|_, _| Ok(Some(TEST_CARD_BYTES))), Ok(true));
        // Serving process observatory option must remain untouched after calibration preflight.
        assert!(crate::nic::options::get().observatory);
    }

    /// When a Gemma 4 alias has an unusable queued FP8 default with `--draft-model` and
    /// `--draft-beside`, applying an explicit or saved BF16 choice with the same primary drafter
    /// must preserve `--draft-beside`, while changing the primary drafter must clear it.
    #[test]
    fn unusable_default_preserves_draft_beside_when_primary_drafter_is_unchanged() {
        use crate::engine::direct_hbm::TEST_CARD_BYTES;
        use crate::engine::fp8_graph::WeightPrecision;
        use crate::server::registry::register_with_capacity;
        if alone_with(&[(ALONE_KEY, "gemma-draft-beside")]).is_some() {
            return;
        }
        let (root, reg, _q3_dir, _mg_dir, q3_h6, common_h6, mut cfg) = direct_site("gemma-draft-beside");
        let gemma_dir = root.0.join("models/gemma-dual");
        let gemma_cfg = crate::engine::gemma4::tests::b31_config()
            .replacen(r#""vocab_size""#, r#""max_position_embeddings": 262144, "vocab_size""#, 1);
        write_checkpoint(&gemma_dir, &gemma_cfg);
        let assistant = root.0.join("models/gemma-assistant");
        write_checkpoint(&assistant, super::super::formats_tests::GEMMA_ASSISTANT);
        let dflash = root.0.join("models/gemma-dflash2");
        write_checkpoint(&dflash, crate::engine::gemma4::spec::dflash::tests::CFG_31B);

        cfg.card_queue = Some(crate::server::card_queue::tests::test_config(&root.0));
        cfg.per_model.push((
            "gemma".into(),
            ModelRunOptions {
                precision: Some(WeightPrecision::Fp8All),
                draft_model: Some(assistant.clone()),
                draft_beside: Some(dflash.clone()),
                parallel: Some(1),
                ..Default::default()
            },
        ));
        let ids = ["first".to_string()];
        let defaults = DirectDefaults { h6: Some(common_h6), ..Default::default() };
        let of = || Selection::from_owners(&q3_owner(&ids, q3_h6.clone()), defaults.clone(), None, None);

        let base_line = add_line("gemma", &gemma_dir, 8192);
        let same_primary = format!(
            r#"{{"weights":"bf16","keys":"bf16","values":"bf16","drafter":"{}","draft":"bf16"}}"#,
            assistant.display()
        );
        let req = json::parse_json(&base_line.replace('}', &format!(",\"formats\":{same_primary}}}"))).unwrap();
        let lines = register_with_capacity(
            &cfg,
            &reg,
            &req,
            Some(&mut of()),
            req.get("formats"),
            &[root.0.join("models")],
            &|| Ok(()),
            &|seen, _| {
                let own = &seen.per_model.iter().find(|(k, _)| k == "gemma").unwrap().1;
                assert_eq!(own.precision, Some(WeightPrecision::Bf16));
                assert_eq!(own.draft_model.as_deref(), Some(assistant.as_path()));
                assert_eq!(own.draft_beside.as_deref(), Some(dflash.as_path()), "effective config must keep draft_beside");
                Ok(Some(TEST_CARD_BYTES))
            },
        )
        .unwrap();
        assert_eq!(lines.lines().count(), 2, "{lines}");

        // Active restore with BF16 and the same primary drafter preserves `draft_beside`.
        publish(&reg, "active", &format!("{lines}\n")).unwrap();
        let mut restored = cfg.clone();
        let mut sel = of();
        assert_eq!(restore_from_with(&mut restored, &reg, Some(&mut sel)), Ok(false));
        let own = &restored.per_model.iter().find(|(k, _)| k == "gemma").unwrap().1;
        assert_eq!(own.precision, Some(WeightPrecision::Bf16));
        assert_eq!(own.draft_model.as_deref(), Some(assistant.as_path()));
        assert_eq!(own.draft_beside.as_deref(), Some(dflash.as_path()));
        assert_eq!(own.formats_lost, None);

        // Changing the primary drafter (e.g. to none or to the block drafter) clears `draft_beside`.
        for (drafter, draft_fmt, expected_model) in [
            ("none".to_string(), "null", None),
            (dflash.display().to_string(), "\"bf16\"", Some(dflash.as_path())),
        ] {
            let changed = format!(
                "{base_line}\n{{\"formats\":{{\"weights\":\"bf16\",\"keys\":\"bf16\",\"values\":\"bf16\",\"drafter\":\"{drafter}\",\"draft\":{draft_fmt}}},\"id\":\"gemma\"}}\n"
            );
            publish(&reg, "active", &changed).unwrap();
            let mut next_cfg = cfg.clone();
            let mut next_sel = of();
            assert_eq!(restore_from_with(&mut next_cfg, &reg, Some(&mut next_sel)), Ok(false));
            let own = &next_cfg.per_model.iter().find(|(k, _)| k == "gemma").unwrap().1;
            assert_eq!(own.draft_model.as_deref(), expected_model);
            assert_eq!(own.draft_beside, None, "changing primary drafter must clear draft_beside");
        }

        // Canonical path equivalence: `--draft-model` via symlink while saved/requested BF16 choice
        // names the real assistant directory (and vice versa) must admit and preserve `draft_beside`,
        // while a genuinely different assistant directory must switch `draft_model` and clear `draft_beside`.
        #[cfg(unix)]
        {
            let link_assistant = root.0.join("models/current-assistant");
            std::os::unix::fs::symlink(&assistant, &link_assistant).unwrap();
            let other_assistant = root.0.join("models/other-assistant");
            write_checkpoint(&other_assistant, super::super::formats_tests::GEMMA_ASSISTANT);

            let mut link_cfg = cfg.clone();
            link_cfg.per_model.iter_mut().find(|(k, _)| k == "gemma").unwrap().1.draft_model =
                Some(link_assistant.clone());

            // 1. Restore saved BF16 naming the real directory when `--draft-model` is a symlink.
            let saved_real = format!(
                "{base_line}\n{{\"formats\":{same_primary},\"id\":\"gemma\"}}\n"
            );
            publish(&reg, "active", &saved_real).unwrap();
            let mut restored_link = link_cfg.clone();
            let mut sel_link = of();
            assert_eq!(restore_from_with(&mut restored_link, &reg, Some(&mut sel_link)), Ok(false));
            let own = &restored_link.per_model.iter().find(|(k, _)| k == "gemma").unwrap().1;
            assert_eq!(own.precision, Some(WeightPrecision::Bf16));
            assert_eq!(own.draft_model.as_deref(), Some(link_assistant.as_path()));
            assert_eq!(own.draft_beside.as_deref(), Some(dflash.as_path()));
            assert_eq!(own.formats_lost, None);

            // 2. Live registration naming the real directory when `--draft-model` is a symlink.
            let link_lines = register_with_capacity(
                &link_cfg,
                &reg,
                &req,
                Some(&mut of()),
                req.get("formats"),
                &[root.0.join("models")],
                &|| Ok(()),
                &|seen, _| {
                    let own = &seen.per_model.iter().find(|(k, _)| k == "gemma").unwrap().1;
                    assert_eq!(own.precision, Some(WeightPrecision::Bf16));
                    assert_eq!(own.draft_model.as_deref(), Some(link_assistant.as_path()));
                    assert_eq!(own.draft_beside.as_deref(), Some(dflash.as_path()));
                    Ok(Some(TEST_CARD_BYTES))
                },
            )
            .unwrap();
            assert_eq!(link_lines.lines().count(), 2, "{link_lines}");

            // 3. Reverse direction: `--draft-model` is the real directory, saved BF16 names the symlink.
            let saved_link = format!(
                "{base_line}\n{{\"formats\":{{\"weights\":\"bf16\",\"keys\":\"bf16\",\"values\":\"bf16\",\"drafter\":\"{}\",\"draft\":\"bf16\"}},\"id\":\"gemma\"}}\n",
                link_assistant.display()
            );
            publish(&reg, "active", &saved_link).unwrap();
            let mut restored_real = cfg.clone();
            let mut sel_real = of();
            assert_eq!(restore_from_with(&mut restored_real, &reg, Some(&mut sel_real)), Ok(false));
            let own = &restored_real.per_model.iter().find(|(k, _)| k == "gemma").unwrap().1;
            assert_eq!(own.precision, Some(WeightPrecision::Bf16));
            assert_eq!(own.draft_model.as_deref(), Some(assistant.as_path()));
            assert_eq!(own.draft_beside.as_deref(), Some(dflash.as_path()));
            assert_eq!(own.formats_lost, None);

            // 4. Usable BF16 default with symlink `--draft-model`: choosing the real directory leaves
            // the start options untouched (`changed == false`) and preserves `draft_beside`.
            let mut usable_link_cfg = link_cfg.clone();
            usable_link_cfg.card_queue = None;
            usable_link_cfg.per_model.iter_mut().find(|(k, _)| k == "gemma").unwrap().1.precision =
                Some(WeightPrecision::Bf16);
            let same_lines = register_with_capacity(
                &usable_link_cfg,
                &reg,
                &req,
                Some(&mut of()),
                req.get("formats"),
                &[root.0.join("models")],
                &|| Ok(()),
                &|seen, _| {
                    let own = &seen.per_model.iter().find(|(k, _)| k == "gemma").unwrap().1;
                    assert_eq!(own.draft_beside.as_deref(), Some(dflash.as_path()));
                    Ok(Some(TEST_CARD_BYTES))
                },
            )
            .unwrap();
            assert_eq!(same_lines.lines().count(), 1, "equivalent default path needs no extra format line: {same_lines}");

            // 5. Genuinely different assistant directory (`other-assistant`): switches `draft_model`
            // and clears `draft_beside`; an unoffered directory outside `roots` is refused.
            let outside_assistant = root.0.join("elsewhere/outside-assistant");
            write_checkpoint(&outside_assistant, super::super::formats_tests::GEMMA_ASSISTANT);
            let outside_req = json::parse_json(&base_line.replace(
                '}',
                &format!(
                    r#","formats":{{"weights":"bf16","keys":"bf16","values":"bf16","drafter":"{}","draft":"bf16"}}}}"#,
                    outside_assistant.display()
                ),
            ))
            .unwrap();
            assert!(
                register_with_capacity(
                    &link_cfg,
                    &reg,
                    &outside_req,
                    Some(&mut of()),
                    outside_req.get("formats"),
                    &[root.0.join("models")],
                    &|| Ok(()),
                    &|_, _| Ok(Some(TEST_CARD_BYTES)),
                )
                .unwrap_err()
                .contains("not one of this model's")
            );
            let saved_other = format!(
                "{base_line}\n{{\"formats\":{{\"weights\":\"bf16\",\"keys\":\"bf16\",\"values\":\"bf16\",\"drafter\":\"{}\",\"draft\":\"bf16\"}},\"id\":\"gemma\"}}\n",
                other_assistant.display()
            );
            publish(&reg, "active", &saved_other).unwrap();
            let mut restored_other = link_cfg;
            let mut sel_other = of();
            assert_eq!(restore_from_with(&mut restored_other, &reg, Some(&mut sel_other)), Ok(false));
            let own = &restored_other.per_model.iter().find(|(k, _)| k == "gemma").unwrap().1;
            assert_eq!(own.precision, Some(WeightPrecision::Bf16));
            assert_eq!(own.draft_model.as_deref(), Some(other_assistant.as_path()));
            assert_eq!(own.draft_beside, None, "genuinely different assistant directory must clear draft_beside");
            assert_eq!(own.formats_lost, None);
        }
    }

    /// Invalid startup drafter settings (`--draft-fp8` without a drafter, `--draft-beside` without
    /// a primary drafter, or `--draft-k` without DSpine/DFusion) must be rejected by shared startup
    /// validation BEFORE `measure_first` probes capacity or invokes calibration, and before routed
    /// startup opens any card.
    #[test]
    fn first_load_calibration_rejects_invalid_drafter_settings_before_calibrating() {
        use crate::engine::direct_hbm::TEST_CARD_BYTES;
        use crate::engine::first_scales::needed;
        use crate::engine::fp8_graph::WeightPrecision;
        use crate::server::direct::{measure_first, run_routed_server};
        use std::cell::Cell;
        if alone_with(&[(ALONE_KEY, "bad-draft-before-cal")]).is_some() {
            return;
        }
        let (root, _reg, _q3_dir, _mg_dir, q3_h6, common_h6, mut cfg) = direct_site("bad-draft-before-cal");
        let gemma_dir = root.0.join("models/gemma-fp8-draft");
        let gemma_cfg = crate::engine::gemma4::tests::b31_config()
            .replacen(r#""vocab_size""#, r#""max_position_embeddings": 262144, "vocab_size""#, 1);
        write_checkpoint(&gemma_dir, &gemma_cfg);
        let dflash = root.0.join("models/gemma-dflash2");
        write_checkpoint(&dflash, crate::engine::gemma4::spec::dflash::tests::CFG_31B);

        cfg.models.push(ModelSpecEntry { id: "gemma".into(), dir: gemma_dir.clone() });
        cfg.per_model.push((
            "gemma".into(),
            ModelRunOptions {
                precision: Some(WeightPrecision::Fp8),
                max_ctx: Some(8192),
                parallel: Some(1),
                ..Default::default()
            },
        ));
        let ids = ["first".to_string()];
        let g4_ids = ["gemma".to_string()];
        let mut owners = q3_owner(&ids, q3_h6);
        owners[3] = Some(DirectAliases { ids: &g4_ids, h6: common_h6, profile: None });
        let mut prepared = cfg.clone();
        crate::server::direct::prepare(&mut prepared, owners.each_ref().map(Option::as_ref)).unwrap();
        assert!(needed(&engine_of(&prepared, "gemma")));

        let (card_probes, lane_checks, measured) = (Cell::new(0), Cell::new(0), Cell::new(0));
        let run = |c: &ServerConfig| {
            card_probes.set(0);
            lane_checks.set(0);
            measured.set(0);
            measure_first(
                c,
                &owners,
                [None, None],
                &|| {
                    lane_checks.set(lane_checks.get() + 1);
                    Ok(())
                },
                &|_, _| Ok(()),
                &|_, _| {
                    card_probes.set(card_probes.get() + 1);
                    Ok(Some(TEST_CARD_BYTES))
                },
                &|_, _, _, _| {
                    measured.set(measured.get() + 1);
                    Ok(())
                },
            )
        };

        // 1. `--draft-fp8 gemma=on` with no drafter: rejected before capacity probe or calibration.
        let mut bad_fp8 = prepared.clone();
        bad_fp8.per_model.iter_mut().find(|(k, _)| k == "gemma").unwrap().1.draft_fp8 = Some(true);
        let err = run(&bad_fp8).unwrap_err();
        assert!(err.contains("--draft-fp8 gemma"), "{err}");
        assert_eq!((card_probes.get(), lane_checks.get(), measured.get()), (0, 0, 0));

        // Routed startup rejects the same un-prepared config before card open / calibration.
        let mut routed_bad_fp8 = cfg.clone();
        routed_bad_fp8.per_model.iter_mut().find(|(k, _)| k == "gemma").unwrap().1.draft_fp8 = Some(true);
        let routed_err = run_routed_server(routed_bad_fp8, owners.clone(), None, None).unwrap_err();
        assert!(routed_err.contains("--draft-fp8 gemma"), "{routed_err}");

        // 2. `--draft-beside` without a primary drafter: rejected before capacity probe or calibration.
        let mut bad_beside = prepared.clone();
        bad_beside.per_model.iter_mut().find(|(k, _)| k == "gemma").unwrap().1.draft_beside = Some(dflash);
        let err_beside = run(&bad_beside).unwrap_err();
        assert!(err_beside.contains("--draft-beside gemma"), "{err_beside}");
        assert_eq!((card_probes.get(), lane_checks.get(), measured.get()), (0, 0, 0));

        // 3. `--draft-k` without DSpine/DFusion: rejected before capacity probe or calibration.
        let mut bad_k = prepared.clone();
        bad_k.draft_k = vec![7];
        let err_k = run(&bad_k).unwrap_err();
        assert!(err_k.contains("--draft-k"), "{err_k}");
        assert_eq!((card_probes.get(), lane_checks.get(), measured.get()), (0, 0, 0));

        // 4. Valid config (no invalid drafter flags) proceeds to calibration normally.
        assert!(run(&prepared).unwrap().is_empty());
        assert_eq!(measured.get(), 1);
    }

    /// Relative `--draft-model` spellings (such as `./gemma-assistant` or a relative symlink) must
    /// persist as absolute paths when an equivalent absolute path is submitted with changed weights,
    /// round-tripping cleanly through `formats::parse` and `restore_from_with` while preserving
    /// `draft_beside` and still rejecting unoffered directories or clearing `draft_beside` on a
    /// genuinely different assistant.
    #[test]
    fn relative_drafter_path_round_trips_through_registry_and_preserves_draft_beside() {
        use crate::engine::direct_hbm::TEST_CARD_BYTES;
        use crate::engine::first_scales::table_to_make;
        use crate::engine::fp8_graph::WeightPrecision;
        use crate::server::registry::register_with_capacity;
        if alone_with(&[(ALONE_KEY, "rel-draft-roundtrip")]).is_some() {
            return;
        }
        struct RestoreCwd(PathBuf);
        impl Drop for RestoreCwd {
            fn drop(&mut self) {
                let _ = std::env::set_current_dir(&self.0);
            }
        }
        let orig_cwd = std::env::current_dir().unwrap();
        let (root, reg, _q3_dir, _mg_dir, q3_h6, common_h6, mut cfg) = direct_site("rel-draft-roundtrip");
        let models_dir = root.0.join("models");
        let gemma_dir = models_dir.join("gemma-rel");
        let gemma_cfg = crate::engine::gemma4::tests::b31_config()
            .replacen(r#""vocab_size""#, r#""max_position_embeddings": 262144, "vocab_size""#, 1);
        write_checkpoint(&gemma_dir, &gemma_cfg);
        let assistant = models_dir.join("gemma-assistant");
        write_checkpoint(&assistant, super::super::formats_tests::GEMMA_ASSISTANT);
        let other_assistant = models_dir.join("other-assistant");
        write_checkpoint(&other_assistant, super::super::formats_tests::GEMMA_ASSISTANT);
        let outside_assistant = root.0.join("elsewhere/outside-assistant");
        write_checkpoint(&outside_assistant, super::super::formats_tests::GEMMA_ASSISTANT);
        let dflash = models_dir.join("gemma-dflash2");
        write_checkpoint(&dflash, crate::engine::gemma4::spec::dflash::tests::CFG_31B);
        let _cwd_guard = RestoreCwd(orig_cwd);
        std::env::set_current_dir(&models_dir).unwrap();

        let rel_assistant = PathBuf::from("./gemma-assistant");
        let abs_assistant = assistant.canonicalize().unwrap();
        cfg.card_queue = Some(crate::server::card_queue::tests::test_config(&root.0));
        cfg.per_model.push((
            "gemma".into(),
            ModelRunOptions {
                precision: Some(WeightPrecision::Fp8All),
                draft_model: Some(rel_assistant.clone()),
                draft_beside: Some(dflash.clone()),
                parallel: Some(1),
                ..Default::default()
            },
        ));
        let ids = ["first".to_string()];
        let defaults = DirectDefaults { h6: Some(common_h6), ..Default::default() };
        let of = || Selection::from_owners(&q3_owner(&ids, q3_h6.clone()), defaults.clone(), None, None);

        let base_line = add_line("gemma", &gemma_dir, 8192);
        let bf16_abs = format!(
            r#"{{"weights":"bf16","keys":"bf16","values":"bf16","drafter":"{}","draft":"bf16"}}"#,
            abs_assistant.display()
        );
        let req = json::parse_json(&base_line.replace('}', &format!(",\"formats\":{bf16_abs}}}"))).unwrap();

        // 1. Live registration against `--draft-model gemma=./gemma-assistant` persists an absolute
        // drafter path (never `./gemma-assistant`), preserves `draft_beside`, and round-trips through restore.
        let lines = register_with_capacity(
            &cfg,
            &reg,
            &req,
            Some(&mut of()),
            req.get("formats"),
            &[models_dir.clone()],
            &|| Ok(()),
            &|seen, _| {
                let own = &seen.per_model.iter().find(|(k, _)| k == "gemma").unwrap().1;
                assert_eq!(own.precision, Some(WeightPrecision::Bf16));
                assert_eq!(own.draft_model.as_deref(), Some(rel_assistant.as_path()));
                assert_eq!(own.draft_beside.as_deref(), Some(dflash.as_path()));
                Ok(Some(TEST_CARD_BYTES))
            },
        )
        .unwrap();
        assert_eq!(lines.lines().count(), 2, "{lines}");
        let fmt_line = lines.lines().nth(1).unwrap();
        assert!(!fmt_line.contains("./gemma-assistant"), "persisted format line must be absolute: {fmt_line}");
        assert!(fmt_line.contains(&abs_assistant.display().to_string()), "{fmt_line}");

        publish(&reg, "active", &format!("{lines}\n")).unwrap();
        let mut restored = cfg.clone();
        let mut sel = of();
        assert_eq!(restore_from_with(&mut restored, &reg, Some(&mut sel)), Ok(false));
        let own = &restored.per_model.iter().find(|(k, _)| k == "gemma").unwrap().1;
        assert_eq!(own.precision, Some(WeightPrecision::Bf16));
        assert_eq!(own.draft_model.as_deref(), Some(rel_assistant.as_path()));
        assert_eq!(own.draft_beside.as_deref(), Some(dflash.as_path()));
        assert_eq!(own.formats_lost, None);

        // 2. Usable BF16 default with `--draft-model gemma=./gemma-assistant`, changing weights to FP8
        // (with a scale table on disk) also persists an absolute path and round-trips cleanly.
        let mut probe_engine = crate::engine::EngineConfig::new(gemma_dir.clone(), PathBuf::new());
        probe_engine.precision = WeightPrecision::Fp8All;
        let table = table_to_make(&probe_engine).unwrap();
        let layers = crate::engine::model_spec(&gemma_dir).unwrap().n_layers;
        let sites: String = (0..layers).flat_map(|l| ["h", "core", "h2", "m"].map(|s| format!("L{l}_{s} 2 30.0 1.0\n"))).collect();
        fs::create_dir_all(table.parent().unwrap()).unwrap();
        fs::write(&table, sites).unwrap();

        let mut bf16_default_cfg = cfg.clone();
        bf16_default_cfg.per_model.iter_mut().find(|(k, _)| k == "gemma").unwrap().1.precision =
            Some(WeightPrecision::Bf16);
        let fp8_abs = format!(
            r#"{{"weights":"fp8","keys":"bf16","values":"bf16","drafter":"{}","draft":"bf16"}}"#,
            abs_assistant.display()
        );
        let fp8_req = json::parse_json(&base_line.replace('}', &format!(",\"formats\":{fp8_abs}}}"))).unwrap();
        let fp8_lines = register_with_capacity(
            &bf16_default_cfg,
            &reg,
            &fp8_req,
            Some(&mut of()),
            fp8_req.get("formats"),
            &[models_dir.clone()],
            &|| Ok(()),
            &|_, _| Ok(Some(TEST_CARD_BYTES)),
        )
        .unwrap();
        assert_eq!(fp8_lines.lines().count(), 2, "{fp8_lines}");
        assert!(!fp8_lines.contains("./gemma-assistant"), "{fp8_lines}");
        publish(&reg, "active", &format!("{fp8_lines}\n")).unwrap();
        let mut restored_fp8 = bf16_default_cfg;
        let mut sel_fp8 = of();
        assert_eq!(restore_from_with(&mut restored_fp8, &reg, Some(&mut sel_fp8)), Ok(false));
        let own_fp8 = &restored_fp8.per_model.iter().find(|(k, _)| k == "gemma").unwrap().1;
        assert_eq!(own_fp8.precision, Some(WeightPrecision::Fp8All));
        assert_eq!(own_fp8.draft_model.as_deref(), Some(rel_assistant.as_path()));
        assert_eq!(own_fp8.draft_beside.as_deref(), Some(dflash.as_path()));
        assert_eq!(own_fp8.formats_lost, None);

        // 3. Relative symlink `--draft-model gemma=./current-assistant` -> `gemma-assistant` also
        // persists an absolute path, preserves `draft_beside`, rejects unoffered directories, and
        // clears `draft_beside` for a genuinely different assistant.
        #[cfg(unix)]
        {
            let link_path = models_dir.join("current-assistant");
            std::os::unix::fs::symlink(&assistant, &link_path).unwrap();
            let rel_link = PathBuf::from("./current-assistant");
            let mut rel_link_cfg = cfg.clone();
            rel_link_cfg.per_model.iter_mut().find(|(k, _)| k == "gemma").unwrap().1.draft_model =
                Some(rel_link.clone());

            let link_lines = register_with_capacity(
                &rel_link_cfg,
                &reg,
                &req,
                Some(&mut of()),
                req.get("formats"),
                &[models_dir.clone()],
                &|| Ok(()),
                &|_, _| Ok(Some(TEST_CARD_BYTES)),
            )
            .unwrap();
            assert_eq!(link_lines.lines().count(), 2, "{link_lines}");
            assert!(!link_lines.contains("./current-assistant"), "{link_lines}");
            publish(&reg, "active", &format!("{link_lines}\n")).unwrap();
            let mut restored_link = rel_link_cfg.clone();
            let mut sel_link = of();
            assert_eq!(restore_from_with(&mut restored_link, &reg, Some(&mut sel_link)), Ok(false));
            let own_link = &restored_link.per_model.iter().find(|(k, _)| k == "gemma").unwrap().1;
            assert_eq!(own_link.draft_model.as_deref(), Some(rel_link.as_path()));
            assert_eq!(own_link.draft_beside.as_deref(), Some(dflash.as_path()));

            // Unoffered directory outside `roots` is refused.
            let outside_req = json::parse_json(&base_line.replace(
                '}',
                &format!(
                    r#","formats":{{"weights":"bf16","keys":"bf16","values":"bf16","drafter":"{}","draft":"bf16"}}}}"#,
                    outside_assistant.display()
                ),
            ))
            .unwrap();
            assert!(
                register_with_capacity(
                    &rel_link_cfg,
                    &reg,
                    &outside_req,
                    Some(&mut of()),
                    outside_req.get("formats"),
                    &[models_dir.clone()],
                    &|| Ok(()),
                    &|_, _| Ok(Some(TEST_CARD_BYTES)),
                )
                .unwrap_err()
                .contains("not one of this model's")
            );

            // Genuinely different assistant clears `draft_beside`.
            let other_req = json::parse_json(&base_line.replace(
                '}',
                &format!(
                    r#","formats":{{"weights":"bf16","keys":"bf16","values":"bf16","drafter":"{}","draft":"bf16"}}}}"#,
                    other_assistant.display()
                ),
            ))
            .unwrap();
            let other_lines = register_with_capacity(
                &rel_link_cfg,
                &reg,
                &other_req,
                Some(&mut of()),
                other_req.get("formats"),
                &[models_dir],
                &|| Ok(()),
                &|_, _| Ok(Some(TEST_CARD_BYTES)),
            )
            .unwrap();
            publish(&reg, "active", &format!("{other_lines}\n")).unwrap();
            let mut restored_other = rel_link_cfg;
            let mut sel_other = of();
            assert_eq!(restore_from_with(&mut restored_other, &reg, Some(&mut sel_other)), Ok(false));
            let own_other = &restored_other.per_model.iter().find(|(k, _)| k == "gemma").unwrap().1;
            assert_eq!(own_other.draft_model.as_deref(), Some(other_assistant.as_path()));
            assert_eq!(own_other.draft_beside, None);
        }
    }

    /// When `GAUDIUM_CARD_LAUNCH` uses `{module}` and any selected PCI card (e.g. the second
    /// replica) reports `module_id = None`, preflight must fail closed before any other alias
    /// calibrates, before registry admission accepts, and before `seat::on_each` spawns any
    /// replica loader thread.
    #[test]
    fn missing_launcher_module_id_is_rejected_during_preflight_before_calibration_or_replica_start() {
        use crate::engine::direct_hbm::{with_test_probes, TestFixture, TEST_CARD_BYTES};
        use crate::engine::multi_card::{pci::PciAddr, seat};
        use crate::server::direct::measure_first;
        use crate::server::registry::{add_with_capacity, restore_from_with_capacity};
        use std::cell::Cell;

        if alone_with(&[
            (ALONE_KEY, "missing-module-preflight"),
            (seat::LAUNCH, "launcher --module {module} --"),
        ])
        .is_some()
        {
            return;
        }
        let (root, reg, q3_dir, _mg_dir, q3_h6, common_h6, mut cfg) = direct_site("missing-module");
        let gemma_dir = root.0.join("models/gemma-mod");
        let gemma_cfg = crate::engine::gemma4::tests::b31_config()
            .replacen(r#""vocab_size""#, r#""max_position_embeddings": 262144, "vocab_size""#, 1);
        write_checkpoint(&gemma_dir, &gemma_cfg);

        // Alias `fp8` (first-load FP8 on valid card `01:00.0`) + alias `gemma` on `01:00.0,02:00.0`
        // where `02:00.0` has readable HBM but `module_id = None`.
        cfg.per_model[0].1.cards = Some("01:00.0".into());
        first_fp8(&mut cfg, "fp8");
        cfg.models.push(ModelSpecEntry { id: "fp8".into(), dir: q3_dir });
        cfg.per_model[1].1.max_ctx = Some(8192);
        cfg.per_model[1].1.cards = Some("01:00.0".into());

        let mut startup_cfg = cfg.clone();
        startup_cfg.models.push(ModelSpecEntry { id: "gemma".into(), dir: gemma_dir.clone() });
        startup_cfg.per_model.push((
            "gemma".into(),
            ModelRunOptions {
                max_ctx: Some(8192),
                parallel: Some(1),
                cards: Some("01:00.0,02:00.0".into()),
                ..Default::default()
            },
        ));
        let q3_ids = ["first".to_string(), "fp8".to_string()];
        let g4_ids = ["gemma".to_string()];
        let mut owners = q3_owner(&q3_ids, q3_h6.clone());
        owners[3] = Some(DirectAliases { ids: &g4_ids, h6: common_h6.clone(), profile: None });
        crate::server::direct::prepare(&mut startup_cfg, owners.each_ref().map(Option::as_ref)).unwrap();
        assert!(crate::engine::first_scales::needed(&engine_of(&startup_cfg, "fp8")));

        let fixture = TestFixture::from_cards(
            &[("01:00.0", 0, Some(TEST_CARD_BYTES)), ("02:00.0", 1, Some(TEST_CARD_BYTES))],
            Err("this machine has 8 cards: name the control node in GAUDIUM_CARD_CONTROL".into()),
        )
        .with_module_id("02:00.0", None);
        let card2 = PciAddr::parse("02:00.0").unwrap().canonical();

        with_test_probes(fixture, || {
            // 1. `measure_first` rejects `gemma`'s missing module_id BEFORE `fp8` calibrates.
            let measured = Cell::new(0usize);
            let err = measure_first(
                &startup_cfg,
                &owners,
                [None, None],
                &|| Ok(()),
                &|_, _| Ok(()),
                &crate::server::context::capacity_for,
                &|_, _, _, _| {
                    measured.set(measured.get() + 1);
                    Ok(())
                },
            )
            .unwrap_err();
            assert_eq!(measured.get(), 0, "another alias must not calibrate when a replica lacks module_id");
            assert!(
                err.contains("gemma") && err.contains(&card2) && err.contains("no module number"),
                "expected alias + card + missing module error, got: {err}"
            );

            // 2. Registry preflight (`add_with_capacity` and `restore_from_with_capacity`)
            //    rejects the alias before accepting or publishing.
            let defaults = DirectDefaults { h6: Some(common_h6.clone()), ..Default::default() };
            let of = || Selection::from_owners(&q3_owner(&q3_ids, q3_h6.clone()), defaults.clone(), None, None);
            let gemma_line = add_line("gemma", &gemma_dir, 8192);
            let gemma_req = json::parse_json(&gemma_line).unwrap();
            let mut reg_cfg = cfg.clone();
            reg_cfg.per_model.push((
                "gemma".into(),
                ModelRunOptions { cards: Some("01:00.0,02:00.0".into()), ..Default::default() },
            ));
            let add_err = add_with_capacity(
                &mut reg_cfg.clone(),
                &reg,
                &gemma_req,
                Some(&mut of()),
                true,
                &crate::server::context::capacity_for,
            )
            .unwrap_err();
            assert!(add_err.contains(&card2) && add_err.contains("no module number"), "{add_err}");

            publish(&reg, "active", "").unwrap();
            publish(&reg, "pending", &format!("{gemma_line}\n")).unwrap();
            let restore_err = restore_from_with_capacity(
                &mut reg_cfg.clone(),
                &reg,
                Some(&mut of()),
                &crate::server::context::capacity_for,
            )
            .unwrap_err();
            assert!(restore_err.contains(&card2) && restore_err.contains("no module number"), "{restore_err}");

            // 3. `seat::on_each` rejects before spawning ANY replica loader thread.
            let mut seat_cfg = crate::engine::EngineConfig::new(gemma_dir.clone(), PathBuf::new());
            seat_cfg.cards = Some("01:00.0,02:00.0".into());
            let spawned = std::sync::atomic::AtomicUsize::new(0);
            let seat_err = seat::on_each(&seat_cfg, None, &|_| {
                spawned.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Err("should not run".into())
            })
            .err()
            .unwrap();
            assert_eq!(spawned.load(std::sync::atomic::Ordering::SeqCst), 0);
            assert!(seat_err.contains(&card2) && seat_err.contains("no module number"), "{seat_err}");
        });
    }

    /// Finding 1: a base registration line with 4096 context must not be rejected in Stage 1A
    /// when a saved Phase 2 context override (8192) satisfies `--parallel alias=2`, while an
    /// unoverridden or invalid saved context still rejects or rolls back cleanly under real
    /// Direct preflight (Qwen3 and Gemma 4).
    #[test]
    fn saved_context_override_satisfies_cli_parallel_override_over_smaller_base_context() {
        let (root, reg, q3_dir, _mg_dir, q3_h6, common_h6, base_cfg) = direct_site("ctx-override-par");
        let gemma_dir = root.0.join("models/gemma-par");
        let gemma_cfg = crate::engine::gemma4::tests::b31_config()
            .replacen(r#""vocab_size""#, r#""max_position_embeddings": 262144, "vocab_size""#, 1);
        write_checkpoint(&gemma_dir, &gemma_cfg);

        let ids = ["first".to_string()];
        let defaults = DirectDefaults { h6: Some(common_h6), ..Default::default() };
        let of = || Selection::from_owners(&q3_owner(&ids, q3_h6.clone()), defaults.clone(), None, None);

        for (alias, dir) in [("q3-par", &q3_dir), ("g4-par", &gemma_dir)] {
            let mut cfg = base_cfg.clone();
            cfg.per_model.push((
                alias.into(),
                ModelRunOptions {
                    parallel: Some(2),
                    ..Default::default()
                },
            ));
            let base_line = add_line(alias, dir, 4096);
            let ctx_8192 = format!(r#"{{"context":8192,"id":"{alias}"}}"#);
            let ctx_4096 = format!(r#"{{"context":4096,"id":"{alias}"}}"#);
            let ctx_0 = format!(r#"{{"context":0,"id":"{alias}"}}"#);

            // Active restore with base 4096 + saved 8192 succeeds and passes real Direct 2-lane preflight.
            publish(&reg, "active", &format!("{base_line}\n{ctx_8192}\n")).unwrap();
            let mut restored = cfg.clone();
            let mut sel = of();
            assert_eq!(restore_from_with(&mut restored, &reg, Some(&mut sel)), Ok(false), "{alias}");
            assert!(restored.models.iter().any(|m| m.id == alias), "{alias}");
            assert!(sel.owner_for(alias).is_some(), "{alias}");
            assert_eq!(ctx_of(&restored, alias), Some(8192), "{alias}");
            let own = &restored.per_model.iter().find(|(k, _)| k == alias).unwrap().1;
            assert_eq!(own.parallel, Some(2), "{alias}");
            assert_eq!(crate::server::ctx_budget::CtxBudget::of(&restored, alias).per_slot(), Ok(4096));
            let owners = sel.as_owners();
            crate::server::direct::prepare(&mut restored, owners.each_ref().map(Option::as_ref)).unwrap();
            let routes = crate::server::direct::routes_of(&restored, owners, None, None, false).unwrap();
            assert!(routes.contains_key(alias), "{alias}");

            // Pending trial with base 4096 + saved 8192 also succeeds.
            publish(&reg, "active", "").unwrap();
            publish(&reg, "pending", &format!("{base_line}\n{ctx_8192}\n")).unwrap();
            let mut trial_ok = cfg.clone();
            let mut trial_sel = of();
            assert_eq!(restore_from_with(&mut trial_ok, &reg, Some(&mut trial_sel)), Ok(true), "{alias}");
            assert_eq!(ctx_of(&trial_ok, alias), Some(8192), "{alias}");

            // Base 4096 alone (no saved context override) is still skipped when accepted.
            publish(&reg, "active", &format!("{base_line}\n")).unwrap();
            let mut skipped = cfg.clone();
            let mut skipped_sel = of();
            assert_eq!(restore_from_with(&mut skipped, &reg, Some(&mut skipped_sel)), Ok(false), "{alias}");
            assert_eq!(ids_of(&skipped), ["first"], "{alias}");
            assert!(skipped_sel.owner_for(alias).is_none(), "{alias}");

            // Pending trial overriding context back to 4096 for 2 lanes fails and rolls back.
            publish(&reg, "active", &format!("{base_line}\n{ctx_8192}\n")).unwrap();
            publish(&reg, "pending", &format!("{base_line}\n{ctx_8192}\n{ctx_4096}\n")).unwrap();
            let mut bad_trial = cfg.clone();
            let mut bad_sel = of();
            let err = restore_from_with(&mut bad_trial, &reg, Some(&mut bad_sel)).unwrap_err();
            assert!(err.contains("at least 8192") || err.contains("4096"), "{alias}: {err}");
            assert_eq!(ids_of(&bad_trial), ["first"], "{alias}");
            assert!(bad_sel.owner_for(alias).is_none(), "{alias}");

            // Accepted base 4096 + broken saved context 0 falls back, rejects 4096/2, and rolls back.
            publish(&reg, "active", &format!("{base_line}\n{ctx_0}\n")).unwrap();
            let mut bad_active = cfg;
            let mut bad_active_sel = of();
            assert_eq!(restore_from_with(&mut bad_active, &reg, Some(&mut bad_active_sel)), Ok(false), "{alias}");
            assert_eq!(ids_of(&bad_active), ["first"], "{alias}");
            assert!(bad_active_sel.owner_for(alias).is_none(), "{alias}");
        }
    }

    /// Finding 2: removing an old base drafter A after saving formats with drafter B or `none`
    /// must not drop the alias during restore, must keep `formats::changed` so re-saving `none`
    /// never exposes stale A, and must still reject/skip if the replacement formats also fail.
    #[test]
    fn removed_base_drafter_superseded_by_saved_formats_keeps_alias_and_rejects_broken_fallback() {
        use crate::engine::load_formats::{Cache, Weights};
        use crate::server::formats::{self, Choice, Drafter};
        use crate::server::registry::register;
        if alone_with(&[(ALONE_KEY, "stale-drafter-formats")]).is_some() {
            return;
        }
        let (root, reg, q3_dir, _mg_dir, q3_h6, _common_h6, cfg) = direct_site("stale-drafter-formats");
        let models_dir = root.0.join("models");
        let drafter_a = models_dir.join("q3-dspine-a");
        let drafter_b = models_dir.join("q3-dspine-b");
        write_dspine(&drafter_a);
        write_dspine(&drafter_b);

        let ids = ["first".to_string()];
        let of = || Selection::from_owners(&q3_owner(&ids, q3_h6.clone()), DirectDefaults::default(), None, None);

        // Register base alias with drafter A while A still exists.
        let base_line = add_line("q3-b", &q3_dir, 8192)
            .replace(r#""draft":"""#, &format!(r#""draft":"{}""#, drafter_a.display()));
        let req_a = json::parse_json(&base_line).unwrap();
        let mut with_a = cfg.clone();
        let mut sel_a = of();
        add_with(&mut with_a, &reg, &req_a, Some(&mut sel_a), true).unwrap();

        let fmt_b_line = {
            let _scope = crate::server::direct::scope_selection(&sel_a);
            let choice_b = Choice {
                parts: Default::default(),
                head_fp8: false,
                weights: Weights::Bf16,
                cache: Cache::Bf16,
                drafter: Drafter::File(drafter_b.clone()),
                draft_fp8: Some(false),
            };
            formats::record(&with_a, "q3-b", &choice_b).unwrap().0.unwrap()
        };
        let bf16_none = Choice {
            parts: Default::default(),
            head_fp8: false,
            weights: Weights::Bf16,
            cache: Cache::Bf16,
            drafter: Drafter::None,
            draft_fp8: None,
        };
        let fmt_none_line = {
            let _scope = crate::server::direct::scope_selection(&sel_a);
            formats::record(&with_a, "q3-b", &bf16_none).unwrap().0.unwrap()
        };

        // Remove superseded drafter A from disk.
        fs::remove_dir_all(&drafter_a).unwrap();

        // 1. Saved formats with drafter B keeps `q3-b`, binds it, and passes real Direct preflight.
        publish(&reg, "active", &format!("{base_line}\n{fmt_b_line}\n")).unwrap();
        let mut restored_b = cfg.clone();
        let mut sel_b = of();
        assert_eq!(restore_from_with(&mut restored_b, &reg, Some(&mut sel_b)), Ok(false));
        assert_eq!(ids_of(&restored_b), ["first", "q3-b"]);
        assert!(sel_b.owner_for("q3-b").is_some());
        let own_b = &restored_b.per_model.iter().find(|(k, _)| k == "q3-b").unwrap().1;
        assert_eq!(own_b.draft_model.as_deref(), Some(drafter_b.as_path()));
        assert_eq!(own_b.formats_lost, None);
        assert!(formats::changed(&restored_b, "q3-b"));
        let owners_b = sel_b.as_owners();
        let mut prep_b = restored_b.clone();
        crate::server::direct::prepare(&mut prep_b, owners_b.each_ref().map(Option::as_ref)).unwrap();
        let routes_b = crate::server::direct::routes_of(&prep_b, owners_b, None, None, false).unwrap();
        assert!(matches!(routes_b.get("q3-b"), Some(crate::server::direct::Route::DSpine { .. })));

        // 2. Saved formats with `none` keeps `q3-b` at K=0, keeps `formats::changed`, re-recording
        // `bf16 + none` preserves the override line, and `describe` omits deleted drafter A.
        publish(&reg, "active", &format!("{base_line}\n{fmt_none_line}\n")).unwrap();
        let mut restored_none = cfg.clone();
        let mut sel_none = of();
        assert_eq!(restore_from_with(&mut restored_none, &reg, Some(&mut sel_none)), Ok(false));
        assert_eq!(ids_of(&restored_none), ["first", "q3-b"]);
        assert!(sel_none.owner_for("q3-b").is_some());
        let own_none = &restored_none.per_model.iter().find(|(k, _)| k == "q3-b").unwrap().1;
        assert_eq!(own_none.draft_model, None);
        assert_eq!(own_none.formats_lost, None);
        assert!(formats::changed(&restored_none, "q3-b"));
        {
            let _scope = crate::server::direct::scope_selection(&sel_none);
            let (re_line, _) = formats::record(&restored_none, "q3-b", &bf16_none).unwrap();
            assert!(
                re_line.as_deref().is_some_and(|l| l.contains(r#""drafter":"none""#)),
                "re-saving none must keep the formats override instead of exposing stale draft A: {re_line:?}"
            );
            let screen = formats::describe_with_capacity(
                &restored_none,
                "q3-b",
                &json::parse_json("{}").unwrap(),
                &|_, _| Ok(Some(crate::engine::direct_hbm::TEST_CARD_BYTES)),
                &[models_dir.clone()],
            )
            .unwrap();
            assert!(!screen.contains("q3-dspine-a"), "deleted base drafter A must not appear in UI options: {screen}");
        }

        // 3. Pending trial adding a new context on top of accepted stale-A + formats-B succeeds.
        publish(&reg, "active", &format!("{base_line}\n{fmt_b_line}\n")).unwrap();
        publish(&reg, "pending", &format!("{base_line}\n{fmt_b_line}\n{{\"context\":16384,\"id\":\"q3-b\"}}\n")).unwrap();
        let mut trial_ctx = cfg.clone();
        let mut sel_ctx = of();
        assert_eq!(restore_from_with(&mut trial_ctx, &reg, Some(&mut sel_ctx)), Ok(true));
        assert_eq!(ctx_of(&trial_ctx, "q3-b"), Some(16384));
        assert_eq!(
            trial_ctx.per_model.iter().find(|(k, _)| k == "q3-b").unwrap().1.draft_model.as_deref(),
            Some(drafter_b.as_path())
        );

        // 4. Live registration (`asked == true`) still rejects a missing base drafter A even with `formats: none`.
        let live_req = json::parse_json(&base_line.replace(
            '}',
            r#","formats":{"weights":"bf16","keys":"bf16","values":"bf16","drafter":"none","draft":null}}"#,
        ))
        .unwrap();
        let live_err = register(&cfg, &reg, &live_req, Some(&mut of()), live_req.get("formats"), &[models_dir.clone()], &|| Ok(())).unwrap_err();
        assert!(live_err.contains("does not exist"), "{live_err}");

        // 5. Saved formats still naming removed drafter A (not superseding A) skips accepted / fails trial.
        let fmt_a_line = fmt_b_line.replace("q3-dspine-b", "q3-dspine-a");
        publish(&reg, "active", &format!("{base_line}\n{fmt_a_line}\n")).unwrap();
        let mut still_a = cfg.clone();
        let mut sel_still_a = of();
        assert_eq!(restore_from_with(&mut still_a, &reg, Some(&mut sel_still_a)), Ok(false));
        assert_eq!(ids_of(&still_a), ["first"]);
        assert!(sel_still_a.owner_for("q3-b").is_none());

        // 6. Removing drafter B too (both A and B gone) must NOT keep `context_only` at K=0:
        // accepted alias is cleanly skipped, and a pending trial fails and rolls back.
        fs::remove_dir_all(&drafter_b).unwrap();
        publish(&reg, "active", &format!("{base_line}\n{{\"context\":16384,\"id\":\"q3-b\"}}\n{fmt_b_line}\n")).unwrap();
        let mut both_gone = cfg.clone();
        let mut sel_gone = of();
        assert_eq!(restore_from_with(&mut both_gone, &reg, Some(&mut sel_gone)), Ok(false));
        assert_eq!(ids_of(&both_gone), ["first"], "must not silently fall back to context_only K=0 when base drafter A is gone");
        assert!(sel_gone.owner_for("q3-b").is_none());

        publish(&reg, "active", "").unwrap();
        publish(&reg, "pending", &format!("{base_line}\n{fmt_b_line}\n")).unwrap();
        let mut trial_gone = cfg;
        let mut sel_trial_gone = of();
        assert!(restore_from_with(&mut trial_gone, &reg, Some(&mut sel_trial_gone)).is_err());
        assert_eq!(ids_of(&trial_gone), ["first"]);
        assert!(sel_trial_gone.owner_for("q3-b").is_none());
    }

    /// Finding 3: on NemoChonk Nano (which ships a built-in MTP block), an explicit `formats`
    /// choice of `drafter: "none", draft: null` must preserve K=0 across `formats::with`, live
    /// registration, registry reload, `direct::prepare` (including re-admission), `formats::current`,
    /// and real Direct `routes_of` planning without auto-enabling MTP again.
    #[test]
    fn nemochonk_nano_preserves_explicit_k0_formats_none_across_reload_and_prepare() {
        use crate::engine::load_formats::{Cache, Weights};
        use crate::server::formats::{self, Choice, Drafter};
        use crate::server::registry::register;
        if alone_with(&[(ALONE_KEY, "nano-k0-formats")]).is_some() {
            return;
        }
        let (root, reg, _q3_dir, _mg_dir, q3_h6, common_h6, mut cfg) = direct_site("nano-k0-formats");
        let nano_dir = root.0.join("models/nano");
        write_nano_checkpoint(&nano_dir);
        cfg.per_model.push((
            "nano".into(),
            ModelRunOptions {
                cards: Some("01:00.0".into()),
                nemochonk_transport: Some(crate::engine::nemochonk::cards::transport::TransportConfig::default()),
                ..Default::default()
            },
        ));
        let ids = ["first".to_string()];
        let defaults = DirectDefaults {
            h6: Some(common_h6),
            nemochonk_transport: Some(crate::engine::nemochonk::cards::transport::TransportConfig::default()),
            ..Default::default()
        };
        let of = || Selection::from_owners(&q3_owner(&ids, q3_h6.clone()), defaults.clone(), None, None);

        // Sanity check: default Nano without formats auto-enables built-in MTP.
        let base_line = add_line("nano", &nano_dir, 8192);
        publish(&reg, "active", &format!("{base_line}\n")).unwrap();
        let mut default_cfg = cfg.clone();
        let mut default_sel = of();
        assert_eq!(restore_from_with(&mut default_cfg, &reg, Some(&mut default_sel)), Ok(false));
        {
            let _scope = crate::server::direct::scope_selection(&default_sel);
            let (cur, _) = formats::current(&default_cfg, "nano").unwrap();
            assert_eq!(cur.drafter, Drafter::Own, "default Nano must auto-enable built-in MTP");
            // The target head from the admitted stage is independent of both the experts and the draft head.
            assert!(!cur.head_fp8);
            let target = Choice { head_fp8: true, ..cur.clone() };
            let (_, changed) = formats::record(&default_cfg, "nano", &target).unwrap();
            assert_eq!(formats::current(&changed, "nano").unwrap().0, target);
            assert_eq!(formats::record(&changed, "nano", &cur).unwrap().0, None);
        }

        // 1. Live registration with explicit `drafter: "none", draft: null` persists both lines
        // and passes real NemoChonk Direct preflight at K=0.
        for expected_weights in [Weights::Bf16, Weights::Fp8Experts] {
            let weights_word = expected_weights.word();
            let fmt_json = format!(
                r#"{{"weights":"{weights_word}","keys":"bf16","values":"bf16","drafter":"none","draft":null}}"#
            );
            let req = json::parse_json(&base_line.replace('}', &format!(",\"formats\":{fmt_json}}}"))).unwrap();
            let lines = register(&cfg, &reg, &req, Some(&mut of()), req.get("formats"), &[], &|| Ok(())).unwrap();
            assert_eq!(lines.lines().count(), 2, "{weights_word}: {lines}");
            assert!(lines.contains(r#""drafter":"none""#) && lines.contains(r#""draft":null"#), "{lines}");

            // 2. Reload (both pending trial and active) preserves K=0 through `prepare`,
            // repeated `prepare`, `formats::current`, and real Direct `routes_of`.
            for (file, expected_trial) in [("pending", true), ("active", false)] {
                publish(&reg, "active", "").unwrap();
                publish(&reg, file, &format!("{lines}\n")).unwrap();
                let mut restored = cfg.clone();
                let mut sel = of();
                assert_eq!(restore_from_with(&mut restored, &reg, Some(&mut sel)), Ok(expected_trial));
                assert!(formats::changed(&restored, "nano"));

                // Pre-prepare BASE (used by the model screen) reports K=0 and returns to default on `Own`.
                {
                    let _scope = crate::server::direct::scope_selection(&sel);
                    let screen = formats::describe_with_capacity(
                        &restored,
                        "nano",
                        &json::parse_json("{}").unwrap(),
                        &|_, _| Ok(Some(crate::engine::direct_hbm::TEST_CARD_BYTES)),
                        &[],
                    )
                    .unwrap();
                    let parsed = json::parse_json(&screen).unwrap();
                    assert_eq!(parsed.get("set").unwrap().get("drafter").unwrap().as_str(), Some("none"));
                    assert!(matches!(parsed.get("set").unwrap().get("draft"), Some(json::JsonValue::Null)));
                    if expected_weights == Weights::Bf16 {
                        let back_own = Choice {
                            parts: Default::default(),
                            head_fp8: false,
                            weights: Weights::Bf16,
                            cache: Cache::Bf16,
                            drafter: Drafter::Own,
                            draft_fp8: Some(false),
                        };
                        assert_eq!(formats::record(&restored, "nano", &back_own).unwrap().0, None);
                    }
                }

                // Startup `direct::prepare` (and re-admission) must keep `own_mtp == false`.
                let owners = sel.as_owners();
                for pass in 0..2 {
                    crate::server::direct::prepare(&mut restored, owners.each_ref().map(Option::as_ref)).unwrap();
                    let own = &restored.per_model.iter().find(|(k, _)| k == "nano").unwrap().1;
                    assert!(!own.own_mtp, "{weights_word} {file} pass {pass}: prepare re-enabled MTP");
                    assert_eq!(own.draft_model, None, "{weights_word} {file} pass {pass}: off sentinel must be cleared");
                }
                {
                    let _scope = crate::server::direct::scope_selection(&sel);
                    let (served, kind) = formats::current(&restored, "nano").unwrap();
                    assert_eq!(served.weights, expected_weights);
                    assert_eq!(served.drafter, Drafter::None);
                    assert_eq!(served.draft_fp8, None);
                    assert_eq!(kind, None);
                }
                let (engine, _) = crate::server::engine_config_of(&restored, "nano", &nano_dir, 8192);
                assert!(engine.spec.is_none(), "{weights_word} {file}: engine config must stay K=0");
                let routes = crate::server::direct::routes_of(&restored, owners, None, None, false).unwrap();
                assert!(
                    matches!(routes.get("nano"), Some(crate::server::direct::Route::NemoChonk { .. })),
                    "{weights_word} {file}: expected admitted NemoChonk route"
                );
            }
        }
    }

    /// The model screen offers every part of a NemoChonk load that has an option. Each click changes that part
    /// alone, passes the checks of a start, and comes back from the registry as it was chosen.
    #[test]
    fn a_click_on_one_part_of_nemochonk_changes_that_part_alone() {
        use crate::engine::part_formats::SCREEN;
        use crate::json::{parse_json, JsonValue};
        use crate::server::formats;
        if alone_with(&[(ALONE_KEY, "nano-part-formats")]).is_some() {
            return;
        }
        let (root, reg, _q3_dir, _mg_dir, q3_h6, common_h6, mut cfg) = direct_site("nano-part-formats");
        let nano_dir = root.0.join("models/nano");
        write_nano_checkpoint(&nano_dir);
        let transport = Some(crate::engine::nemochonk::cards::transport::TransportConfig::default());
        cfg.per_model.push((
            "nano".into(),
            ModelRunOptions { cards: Some("01:00.0".into()), nemochonk_transport: transport, ..Default::default() },
        ));
        let defaults = DirectDefaults { h6: Some(common_h6), nemochonk_transport: transport, ..Default::default() };
        let mut sel = Selection::from_owners(&q3_owner(&["first".to_string()], q3_h6), defaults, None, None);
        publish(&reg, "active", &format!("{}\n", add_line("nano", &nano_dir, 8192))).unwrap();
        assert_eq!(restore_from_with(&mut cfg, &reg, Some(&mut sel)), Ok(false));
        let _scope = crate::server::direct::scope_selection(&sel);
        let screen = |cfg: &ServerConfig, asked: &str| {
            let room = |_: &ServerConfig, _: &str| Ok(Some(crate::engine::direct_hbm::TEST_CARD_BYTES));
            parse_json(&formats::describe_with_capacity(cfg, "nano", &parse_json(asked).unwrap(), &room, &[]).unwrap()).unwrap()
        };
        let part = |view: &JsonValue, key: &str| {
            view.get("parts").and_then(JsonValue::as_array).unwrap().iter()
                .find(|p| p.get("key").and_then(JsonValue::as_str) == Some(key)).cloned().unwrap_or_else(|| panic!("no part {key}"))
        };
        let option = |p: &JsonValue, value: &str| {
            p.get("options").and_then(JsonValue::as_array).unwrap().iter()
                .find(|o| o.get("value").and_then(JsonValue::as_str) == Some(value)).cloned().unwrap()
        };
        let word = |v: &JsonValue, key: &str| v.get(key).and_then(JsonValue::as_str).map(str::to_string);
        let first = screen(&cfg, "{}");
        let set = formats::current(&cfg, "nano").unwrap().0;
        assert_eq!(word(&part(&first, "weights"), "value").as_deref(), Some("bf16"));
        for (i, (key, _)) in SCREEN.iter().enumerate() {
            let own = part(&first, key);
            let usual = if key.to_lowercase().ends_with("experts") { "file" } else { "bf16" };
            assert_eq!(word(&own, "value").as_deref(), Some(usual), "{key}");
            let fp8 = option(&own, "fp8");
            assert_eq!(word(&fp8, "state").as_deref(), Some("ok"), "{key}: {fp8:?}");
            // (nothing goes with the click)
            assert!(fp8.get("also").and_then(JsonValue::as_array).unwrap().is_empty(), "{key}: {fp8:?}");
            let chosen = formats::parse(fp8.get("formats").unwrap()).unwrap();
            let moved: Vec<usize> = (0..SCREEN.len()).filter(|&k| chosen.parts.all()[k] != set.parts.all()[k]).collect();
            assert_eq!(moved, [i], "{key}");
            assert_eq!((chosen.head_fp8, chosen.cache, chosen.draft_fp8), (set.head_fp8, set.cache, set.draft_fp8), "{key}");
            // the load that follows runs it, and the way back leaves no line
            let (line, next) = formats::record(&cfg, "nano", &chosen).unwrap();
            assert!(line.is_some(), "{key}");
            assert_eq!(formats::current(&next, "nano").unwrap().0, chosen, "{key}");
            assert_eq!(formats::record(&next, "nano", &set).unwrap().0, None, "{key}");
            if *key == "dense" {
                let saved = parse_json(line.as_deref().unwrap()).unwrap();
                let reloaded = formats::apply(&cfg, "nano", saved.get("formats").unwrap()).unwrap();
                let mixed = screen(&reloaded, "{}");
                assert_eq!(word(&part(&mixed, "weights"), "value").as_deref(), Some("mixed"));
                let label = word(&mixed, "label").unwrap();
                assert!(label.contains("experts as in the file") && label.contains("dense blocks and shared experts FP8"), "{label}");
                assert!(!label.contains("BF16 weights"));
                assert_eq!(formats::parse(mixed.get("set").unwrap()).unwrap(), chosen);
                // Selecting the baseline preset removes a mix even if its aggregate word was already bf16.
                let preset = option(&part(&mixed, "weights"), "bf16");
                assert_eq!(formats::parse(preset.get("formats").unwrap()).unwrap(), set);
            }
            if usual == "file" {
                let refused = option(&own, "bf16");
                assert_eq!(word(&refused, "state").as_deref(), Some("never"));
                assert!(word(&refused, "why").unwrap().contains("four bits"), "{refused:?}");
                // A fabricated request must get the same refusal as the disabled control.
                let mut invalid = set.clone();
                invalid.parts = set.parts.with(i, crate::engine::part_formats::PartFormat::Bf16);
                assert!(formats::record(&cfg, "nano", &invalid).err().unwrap().contains("four bits"));
            }
        }
        // the output layer is a part like the others
        let head = option(&part(&first, "head"), "fp8");
        let chosen = formats::parse(head.get("formats").unwrap()).unwrap();
        assert!(chosen.head_fp8 && chosen.parts == set.parts, "{head:?}");
        let no_draft = option(&part(&first, "drafter"), "none");
        let off = formats::parse(no_draft.get("formats").unwrap()).unwrap();
        assert_eq!(off.parts, set.parts.without_drafter());
        assert_eq!(off.draft_fp8, None);
        let draft_head = option(&part(&first, "draft"), "fp8");
        assert_eq!(word(&draft_head, "state").as_deref(), Some("ok"), "{draft_head:?}");
        let changed = formats::parse(draft_head.get("formats").unwrap()).unwrap();
        assert_eq!((changed.parts, changed.draft_fp8, changed.head_fp8), (set.parts, Some(true), false));
        // An old choice without parts stays readable.
        let old = parse_json(r#"{"weights":"bf16","keys":"bf16","values":"bf16","drafter":"own","draft":"bf16"}"#).unwrap();
        assert_eq!(formats::current(&formats::apply(&cfg, "nano", &old).unwrap(), "nano").unwrap().0, set);
        assert!(formats::parse(&parse_json(r#"{"weights":"bf16","keys":"bf16","values":"bf16","drafter":"none","dense":"fp9"}"#).unwrap()).is_err());
        assert_eq!(formats::parse(&parse_json(&formats::json_of(&chosen)).unwrap()).unwrap(), chosen);
    }

    #[test]
    fn removing_the_last_cli_override_checks_the_load_before_accepting_the_trial() {
        use crate::engine::direct_hbm::SCAL_OVERHEAD;
        use crate::server::direct::{plan, scope_selection};
        use crate::server::registry::restore_from_with_capacity;
        if alone_with(&[(ALONE_KEY, "last-cli-override")]).is_some() {
            return;
        }
        let (_root, reg, dir, _, h6, _, mut cli) = direct_site("last-cli-override");
        let ids = ["first".to_string(), "other".to_string()];
        let mut sel = Selection::from_owners(&q3_owner(&ids, h6), DirectDefaults::default(), None, None);
        cli.models.push(ModelSpecEntry { id: "other".into(), dir });
        cli.per_model.push(("other".into(), cli.per_model[0].1.clone()));
        let bytes = |ctx| {
            let _scope = scope_selection(&sel);
            let mut cfg = cli.clone();
            cfg.per_model[0].1.max_ctx = Some(ctx);
            plan(&mut cfg, "first", None).unwrap().unwrap().bytes
        };
        let (small, large) = (bytes(8192), bytes(32_768));
        assert!(small < large);
        let card = SCAL_OVERHEAD + small + (large - small) / 2;
        cli.per_model[0].1.max_ctx = Some(32_768);
        let saved = "{\"context\":8192,\"id\":\"first\"}\n";
        publish(&reg, "active", saved).unwrap();
        publish(&reg, "pending", "").unwrap();

        let mut cfg = cli.clone();
        let restore = |cfg: &mut ServerConfig, sel: &mut Selection| {
            // (the other alias has a roomy card of its own, which must not admit this one)
            restore_from_with_capacity(cfg, &reg, Some(sel), &|_, id| {
                Ok(Some(if id == "first" { card } else { crate::engine::direct_hbm::TEST_CARD_BYTES }))
            })
        };
        let error = restore(&mut cfg, &mut sel).unwrap_err();
        assert!(error.contains("card memory") || error.contains("does not fit"), "{error}");
        assert_eq!(ctx_of(&cfg, "first"), Some(32_768));
        assert_eq!(fs::read_to_string(reg.join("active")).unwrap(), saved);
        assert_eq!(restore(&mut cfg, &mut sel), Ok(false));
        assert_eq!(ids_of(&cfg), ["first", "other"]);
        assert_eq!(ctx_of(&cfg, "first"), Some(8192));
        assert!(ids.iter().all(|id| sel.owner_for(id).is_some()));

        cli.per_model[0].1.max_ctx = Some(8192);
        publish(&reg, "pending", "").unwrap();
        assert_eq!(restore(&mut cli, &mut sel), Ok(true));
    }

    /// Resetting saved formats (or context) back to defaults removes lines from `pending` without
    /// adding any new line. A valid reset restores the alias's default precision/drafter cleanly,
    /// while a reset whose resulting default is refused must fail the trial and roll back to
    /// `active`, preserving the effective alias and precision on subsequent restart.
    #[test]
    fn reset_to_defaults_preserves_valid_alias_and_rolls_back_unusable_default_trial() {
        use crate::engine::fp8_graph::WeightPrecision;
        use crate::engine::load_formats::{Cache, Weights};
        use crate::server::formats::{self, Choice, Drafter};
        if alone_with(&[(ALONE_KEY, "reset-defaults-rollback")]).is_some() {
            return;
        }
        let (root, reg, q3_dir, _mg_dir, q3_h6, common_h6, cfg) = direct_site("reset-defaults-rollback");
        let models_dir = root.0.join("models");
        let q38_dir = models_dir.join("q38-reset");
        write_checkpoint(&q38_dir, &super::super::holo4_tests::config(false));
        let nano_dir = models_dir.join("nano-reset");
        write_nano_checkpoint(&nano_dir);
        let drafter_a = models_dir.join("q3-dspine-a");
        let drafter_b = models_dir.join("q3-dspine-b");
        write_dspine(&drafter_a);
        write_dspine(&drafter_b);

        let ids = ["first".to_string()];
        let defaults = DirectDefaults {
            h6: Some(common_h6),
            nemochonk_transport: Some(crate::engine::nemochonk::cards::transport::TransportConfig::default()),
            ..Default::default()
        };
        let of = || Selection::from_owners(&q3_owner(&ids, q3_h6.clone()), defaults.clone(), None, None);

        // 1. Valid reset to defaults (Qwen3 with saved FP8 reset back to CLI/default BF16,
        // and Nano with saved K=0 `none` reset back to default built-in MTP).
        let q3_base = add_line("q3-reset", &q3_dir, 8192);
        let q3_fp8_fmt = r#"{"formats":{"weights":"fp8","keys":"bf16","values":"bf16","drafter":"none","draft":null},"id":"q3-reset"}"#;
        let mut q3_cli = cfg.clone();
        q3_cli.per_model.push((
            "q3-reset".into(),
            ModelRunOptions {
                precision: Some(WeightPrecision::Bf16),
                ..Default::default()
            },
        ));
        publish(&reg, "active", &format!("{q3_base}\n{q3_fp8_fmt}\n")).unwrap();
        publish(&reg, "pending", &format!("{q3_base}\n")).unwrap();
        let mut reset_q3 = q3_cli;
        let mut sel_q3 = of();
        assert_eq!(restore_from_with(&mut reset_q3, &reg, Some(&mut sel_q3)), Ok(true));
        assert_eq!(ids_of(&reset_q3), ["first", "q3-reset"]);
        assert!(sel_q3.owner_for("q3-reset").is_some());
        assert!(!formats::changed(&reset_q3, "q3-reset"));
        let own_q3 = &reset_q3.per_model.iter().find(|(k, _)| k == "q3-reset").unwrap().1;
        assert_eq!(own_q3.precision, Some(WeightPrecision::Bf16));
        {
            let _scope = crate::server::direct::scope_selection(&sel_q3);
            let (cur, _) = formats::current(&reset_q3, "q3-reset").unwrap();
            assert_eq!(cur, Choice { parts: Default::default(), head_fp8: false, weights: Weights::Bf16, cache: Cache::Bf16, drafter: Drafter::None, draft_fp8: None });
        }

        let nano_base = add_line("nano-reset", &nano_dir, 8192);
        let nano_k0_fmt = r#"{"formats":{"weights":"bf16","keys":"bf16","values":"bf16","drafter":"none","draft":null},"id":"nano-reset"}"#;
        let mut nano_cli = cfg.clone();
        nano_cli.per_model.push((
            "nano-reset".into(),
            ModelRunOptions {
                cards: Some("01:00.0".into()),
                nemochonk_transport: Some(crate::engine::nemochonk::cards::transport::TransportConfig::default()),
                ..Default::default()
            },
        ));
        publish(&reg, "active", &format!("{nano_base}\n{nano_k0_fmt}\n")).unwrap();
        publish(&reg, "pending", &format!("{nano_base}\n")).unwrap();
        let mut reset_nano = nano_cli;
        let mut sel_nano = of();
        assert_eq!(restore_from_with(&mut reset_nano, &reg, Some(&mut sel_nano)), Ok(true));
        assert!(!formats::changed(&reset_nano, "nano-reset"));
        let nano_owners = sel_nano.as_owners();
        crate::server::direct::prepare(&mut reset_nano, nano_owners.each_ref().map(Option::as_ref)).unwrap();
        assert!(reset_nano.per_model.iter().find(|(k, _)| k == "nano-reset").unwrap().1.own_mtp);
        let nano_routes = crate::server::direct::routes_of(&reset_nano, nano_owners, None, None, false).unwrap();
        assert!(matches!(nano_routes.get("nano-reset"), Some(crate::server::direct::Route::NemoChonk { .. })));

        // 2. Unusable default reset in Stage 1B (no context line) and Phase 2 (with context line):
        // CLI `--precision q38=fp8-all` without scale table under card queue, while `active` keeps
        // a working BF16 override. Removing `formats` in `pending` must fail the trial and roll back
        // so the next start preserves `q38` and its BF16 precision.
        let mut queued = cfg.clone();
        queued.card_queue = Some(crate::server::card_queue::tests::test_config(&root.0));
        first_fp8(&mut queued, "q38");
        let q38_base = add_line("q38", &q38_dir, 8192);
        let q38_bf16 = r#"{"formats":{"weights":"bf16","keys":"bf16","values":"bf16","drafter":"none","draft":null},"id":"q38"}"#;
        let q38_ctx = r#"{"context":16384,"id":"q38"}"#;
        for (label, active_text, pending_text, want_ctx) in [
            ("stage1b-reset", format!("{q38_base}\n{q38_bf16}\n"), format!("{q38_base}\n"), 8192),
            ("phase2-reset", format!("{q38_base}\n{q38_ctx}\n{q38_bf16}\n"), format!("{q38_base}\n{q38_ctx}\n"), 16384),
        ] {
            publish(&reg, "active", &active_text).unwrap();
            publish(&reg, "pending", &pending_text).unwrap();
            let mut trial_cfg = queued.clone();
            let mut trial_sel = of();
            let err = restore_from_with(&mut trial_cfg, &reg, Some(&mut trial_sel)).unwrap_err();
            assert!(err.contains("activation-scale table"), "{label}: {err}");
            assert_eq!(ids_of(&trial_cfg), ["first"], "{label}: failed reset trial must roll back");
            assert!(trial_sel.owner_for("q38").is_none(), "{label}");
            // Next start without `pending` recovers `active` with effective BF16 precision intact.
            let mut recovered = queued.clone();
            let mut rec_sel = of();
            assert_eq!(restore_from_with(&mut recovered, &reg, Some(&mut rec_sel)), Ok(false), "{label}");
            assert_eq!(ids_of(&recovered), ["first", "q38"], "{label}");
            assert!(rec_sel.owner_for("q38").is_some(), "{label}");
            assert_eq!(ctx_of(&recovered, "q38"), Some(want_ctx), "{label}");
            let own = &recovered.per_model.iter().find(|(k, _)| k == "q38").unwrap().1;
            assert_eq!(own.precision, Some(WeightPrecision::Bf16), "{label}");
            assert_eq!(own.formats_lost, None, "{label}");
        }

        // 3. Stage 1A failing reset: removing `formats(B)` exposes deleted base drafter A,
        // and removing `context(8192)` exposes base 4096 under `--parallel alias=2`. Both trials
        // must fail and roll back rather than dropping the accepted alias.
        let base_a = add_line("q3-b", &q3_dir, 8192)
            .replace(r#""draft":"""#, &format!(r#""draft":"{}""#, drafter_a.display()));
        let fmt_b = format!(
            r#"{{"formats":{{"weights":"bf16","keys":"bf16","values":"bf16","drafter":"{}","draft":"bf16"}},"id":"q3-b"}}"#,
            drafter_b.display()
        );
        fs::remove_dir_all(&drafter_a).unwrap();
        publish(&reg, "active", &format!("{base_a}\n{fmt_b}\n")).unwrap();
        publish(&reg, "pending", &format!("{base_a}\n")).unwrap();
        let mut stale_trial = cfg.clone();
        let mut stale_sel = of();
        assert!(restore_from_with(&mut stale_trial, &reg, Some(&mut stale_sel)).is_err());
        assert_eq!(ids_of(&stale_trial), ["first"]);
        let mut rec_b = cfg.clone();
        let mut rec_b_sel = of();
        assert_eq!(restore_from_with(&mut rec_b, &reg, Some(&mut rec_b_sel)), Ok(false));
        assert_eq!(ids_of(&rec_b), ["first", "q3-b"]);
        assert_eq!(
            rec_b.per_model.iter().find(|(k, _)| k == "q3-b").unwrap().1.draft_model.as_deref(),
            Some(drafter_b.as_path())
        );

        let mut par_cfg = cfg;
        par_cfg.per_model.push(("q3-par".into(), ModelRunOptions { parallel: Some(2), ..Default::default() }));
        let par_base = add_line("q3-par", &q3_dir, 4096);
        let par_ctx = r#"{"context":8192,"id":"q3-par"}"#;
        publish(&reg, "active", &format!("{par_base}\n{par_ctx}\n")).unwrap();
        publish(&reg, "pending", &format!("{par_base}\n")).unwrap();
        let mut par_trial = par_cfg.clone();
        let mut par_sel = of();
        assert!(restore_from_with(&mut par_trial, &reg, Some(&mut par_sel)).is_err());
        assert_eq!(ids_of(&par_trial), ["first"]);
        let mut rec_par = par_cfg;
        let mut rec_par_sel = of();
        assert_eq!(restore_from_with(&mut rec_par, &reg, Some(&mut rec_par_sel)), Ok(false));
        assert_eq!(ids_of(&rec_par), ["first", "q3-par"]);
        assert_eq!(ctx_of(&rec_par, "q3-par"), Some(8192));
    }
}

#[test]
fn single_slot_context_alignment_saturates_before_it_overflows() {
    use crate::server::KV_CHUNK;
    let harness = build_embed_harness(&[("first", true, Some("last"))], 4096, 64, 1, Vec::new(), None);
    let mut cfg = harness.h.state.cfg.clone();
    let largest = u64::MAX / KV_CHUNK * KV_CHUNK;
    let cap = 32768;
    for embeds in [false, true] {
        let model = Dir(make_temp_model("ctx-overflow", embeds, None));
        let path = model.0.join("config.json");
        let capped = fs::read_to_string(&path).unwrap();
        let uncapped = capped.replace(",\n            \"max_position_embeddings\": 32768", "");
        assert_ne!(capped, uncapped);
        for (config, expected) in [(capped, cap), (uncapped, largest)] {
            fs::write(&path, config).unwrap();
            for requested in [largest, largest + 1, u64::MAX] {
                cfg.max_ctx = requested;
                assert_eq!(served_max_ctx(&cfg, "m", &model.0), expected, "embeds={embeds} requested={requested}");
            }
        }
        if !embeds {
            cfg.max_ctx = 0;
            assert_eq!(served_max_ctx(&cfg, "m", &model.0), KV_CHUNK);
        }
    }
}

/// Registration and the Direct routes read the one split of the context (`ctx_budget`).
#[test]
fn real_admission_and_direct_route_callers_use_the_shared_split() {
    use crate::model_spec::ModelFamily;
    use crate::server::admission::served_max_ctx_over;
    use crate::server::ctx_budget::CtxBudget;
    use crate::server::KV_CHUNK;
    // (the harness gives the settings of a plain server and removes its directory, also after a failure)
    let harness = build_embed_harness(&[("first", true, Some("last"))], 4096, 64, 1, Vec::new(), None);
    let base = &harness.h.state.cfg;
    let dir = base.models[0].dir.join("qwen");
    std::fs::create_dir(&dir).unwrap();
    std::fs::write(dir.join("config.json"), crate::vision::test_util::QWEN38_27B_CONFIG).unwrap();
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let h6 = dir.join("h6.bin");
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    std::fs::write(&h6, b"h6").unwrap();

    let make_cfg = |max_ctx: u64, parallel: u64, family: Option<ModelFamily>| {
        let mut cfg = base.clone();
        cfg.mock_engine = None;
        cfg.models = vec![ModelSpecEntry { id: "m".into(), dir: dir.clone() }];
        cfg.max_ctx = max_ctx;
        cfg.per_model = vec![("m".into(), ModelRunOptions { direct_family: family, parallel: Some(parallel), ..Default::default() })];
        cfg
    };

    // 1. Admission (`served_max_ctx` / `served_max_ctx_over`) splits once in whole chunks and
    // preserves single-slot and fallback semantics.
    let cfg_uneven = make_cfg(100_000, 3, Some(ModelFamily::Qwen35Dense));
    assert_eq!(CtxBudget::of(&cfg_uneven, "m"), CtxBudget { total: 100_000, slots: 3 });
    assert_eq!(served_max_ctx(&cfg_uneven, "m", &dir), 32_768);
    assert_eq!(
        served_max_ctx_over(&cfg_uneven, "m", &dir, CtxBudget { total: 8192, slots: 4 }),
        KV_CHUNK
    );
    // Single-slot keeps the whole budget (aligned up by admission and clamped to model max).
    let cfg_single = make_cfg(5000, 1, Some(ModelFamily::Qwen35Dense));
    assert_eq!(served_max_ctx(&cfg_single, "m", &dir), 8192);

    // 2. Direct route admission (`direct::aliases::routes_of`) refuses too-small budgets for
    // Qwen3, Qwen4, and Muse Glimmer, both when `slots * KV_CHUNK` fits and when it overflows.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        use crate::server::direct::{routes_of, DirectAliases};
        let ids = [String::from("m")];
        let alias = DirectAliases { ids: &ids, h6: h6.clone(), profile: None };
        let overflow_slots = (u64::MAX / KV_CHUNK) + 1;
        for (slot_idx, family) in [
            (0usize, ModelFamily::Qwen35Dense),
            (1usize, ModelFamily::Qwen4Moe),
            (2usize, ModelFamily::MuseGlimmer),
        ] {
            let mut owners: [Option<DirectAliases<'_>>; 6] = [None, None, None, None, None, None];
            owners[slot_idx] = Some(alias.clone());

            let cfg_small = make_cfg(8192, 4, Some(family));
            let err_small = routes_of(&cfg_small, owners.clone(), None, None, false)
                .err()
                .expect("too-small multi-slot budget must be refused");
            assert!(
                err_small.starts_with("Direct alias m: a context of 8192 tokens split over 4 parallel slots")
                    && err_small.contains("at least 16384"),
                "{family:?}: {err_small}"
            );

            let cfg_overflow = make_cfg(8192, overflow_slots, Some(family));
            let err_overflow = routes_of(&cfg_overflow, owners, None, None, false)
                .err()
                .expect("overflowing minimum budget must be refused without wrapping");
            assert!(
                err_overflow.starts_with("Direct alias m: a context of 8192 tokens")
                    && err_overflow.contains("exceed the maximum context budget")
                    && !err_overflow.contains("at least "),
                "{family:?}: {err_overflow}"
            );
        }
    }
}

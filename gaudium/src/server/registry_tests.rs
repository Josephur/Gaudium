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
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn registry_and_context_checks_leave_direct_workers_the_original_environment() {
    use crate::kernels::{all_elf_mappings, KernelEnv};
    use direct::{Comparison, Route};
    // Run without inherited ELF overrides or the enclosing test process's other workers.
    if std::env::var_os("REGISTRY_GRAPH_CHILD").is_none() {
        let test = "server::http_tests::registry_tests::registry_and_context_checks_leave_direct_workers_the_original_environment";
        let registry = Dir(std::env::temp_dir().join(format!("gaudium-refused-registry-{}", std::process::id())));
        fs::create_dir(&registry.0).unwrap();
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test, "--nocapture"])
            .env_clear()
            .env("REGISTRY_GRAPH_CHILD", "1")
            .env("GAUDIUM_MODEL_REGISTRY", &registry.0)
            .env("GC_KERNEL_PATH", "/original")
            .output().unwrap();
        assert!(child.status.success(), "{child:?}");
        assert!(String::from_utf8_lossy(&child.stdout).contains("1 passed"));
        return;
    }
    let (base, model, mut cfg) = setup("registry-graph");
    cfg.mock_engine = None;
    cfg.no_cache = false;
    cfg.cache_dir = Some(base.0.join("cache"));
    cfg.kernels_dir = model.0.clone();
    let environment = || std::env::vars_os().collect::<BTreeMap<_, _>>();
    let before = environment();
    let card = context::capacity(&cfg).unwrap();
    let registry = PathBuf::from(std::env::var_os("GAUDIUM_MODEL_REGISTRY").unwrap());
    let h6 = base.0.join("h6");
    fs::write(&h6, b"h6").unwrap();
    cfg.models[0].dir = base.0.clone();
    fs::write(cfg.models[0].dir.join("config.json"), holo4_tests::config(false)).unwrap();
    cfg.per_model = vec![("first".into(), ModelRunOptions { parallel: Some(1), ..Default::default() })];
    cfg.vision = false;
    cfg.prefix_slots = 0;
    direct::select_for_tests(std::array::from_fn(|i| if i == 0 { vec!["first".into()] } else { vec![] }), h6.clone());
    let route = |bytes| Comparison::Aliases([("first".into(), Route::Q3Batch {
        h6: h6.clone(), profile: None, bytes, beside: None,
    })].into());
    let direct = route(1);
    let saved = r#"{"id":"first","context":2048}"#;
    publish(&registry, "active", saved).unwrap();
    let mut restored = cfg.clone();
    assert_eq!(restore_from(&mut restored, &registry), Ok(false));
    // A saved context is rounded to whole cache chunks.
    assert_eq!(restored.per_model[0].1.max_ctx, Some(KV_CHUNK));
    assert!(launch_checks(&restored, card, Some(&direct), || panic!("Direct needs no glue")).unwrap().is_empty());
    assert_eq!(environment(), before);

    // A removal-only trial reverts to the command line settings.
    publish(&registry, "pending", "").unwrap();
    crate::server::registry::restore(&mut cfg).unwrap();
    assert_eq!(cfg.per_model[0].1.max_ctx, None);

    // Synthetic Qwen4 metadata without a PLE table. The graph planner
    // reads the headers and fingerprints the kernels without executing them.
    crate::engine::qwen4::direct::fp8_request(&model.0);
    let config = model.0.join("config.json");
    let text = fs::read_to_string(&config).unwrap().replace(r#""ple_layer_ids": [2]"#, r#""ple_layer_ids": []"#);
    fs::write(config, text).unwrap();
    fs::write(model.0.join("model.safetensors"), b"\x02\0\0\0\0\0\0\0{}").unwrap();
    fs::write(model.0.join("libgaudium_tpc.so"), []).unwrap();
    let mappings = all_elf_mappings();
    cfg.models.push(ModelSpecEntry { id: "graph".into(), dir: model.0.clone() });
    cfg.per_model.push(("graph".into(), ModelRunOptions { max_ctx: Some(4096), ..Default::default() }));
    let (engine, _) = engine_config_of(&cfg, "graph", &model.0, 4096);
    let error = crate::engine::launch_check(&engine, card).err().unwrap();
    assert!(error.contains("required kernel ELF"), "{error}");
    assert_eq!(environment(), before);
    for (_, file) in &mappings {
        fs::write(model.0.join(file), []).unwrap();
    }
    assert_eq!(context::check(&cfg, "graph"), Ok(None));
    assert!(!KernelEnv::server_configured_for(&model.0));
    assert_eq!(environment(), before);

    // Only the cached workspace makes this alias too large. The isolated
    // probe sees the resolved graph settings, with no changes to the parent.
    let cache = cfg.cache_dir.as_ref().unwrap();
    fs::create_dir_all(cache).unwrap();
    let fixture = cache.join("test-workspace");
    fs::write(&fixture, []).unwrap();
    let trial = r#"{"id":"graph","context":4096}"#;
    publish(&registry, "pending", trial).unwrap();
    let why = restore_from(&mut cfg.clone(), &registry).unwrap_err();
    assert!(why.contains("cached recipes"), "{why}");
    let why = crate::server::registry::before_calibration(&cfg).unwrap_err();
    assert!(why.contains("cached recipes"), "{why}");
    let why = launch_checks(&cfg, card, Some(&direct), || panic!("cached workspace cannot fit")).unwrap_err();
    assert!(why.contains("cached recipes"), "{why}");
    assert_eq!(fs::read_to_string(registry.join("active")).unwrap(), saved);
    publish(&registry, "trial", "").unwrap();
    let refused = launch_checks(&cfg, card, Some(&direct), || panic!("no eligible graph")).unwrap();
    assert!(refused["graph"].contains("cached recipes"));
    let mut alone = cfg.clone();
    alone.models.remove(0);
    let why = launch_checks(&alone, card, None, || panic!("graph cannot fit")).unwrap_err();
    assert!(why.contains("cached recipes"), "{why}");
    // Context requests on an already-running Direct-only server still
    // have to inspect recipes without modifying the frozen parent.
    gaudium_base::environment::finish_server_startup().unwrap();
    assert!(context::check(&cfg, "graph").unwrap_err().contains("cached recipes"));
    assert_eq!(environment(), before);
    fs::remove_file(fixture).unwrap();
    fs::remove_dir(cache).unwrap();

    let why = launch_checks(&cfg, card, Some(&route(u64::MAX)), || panic!("a refused trial cannot install graph defaults")).unwrap_err();
    assert!(why.contains("model registry: first needs"), "{why}");
    assert_eq!(fs::read_to_string(registry.join("active")).unwrap(), saved);
    assert_eq!(environment(), before);

    // Graph setup failures leave unrelated, unchanged aliases available.
    let refused = launch_checks(&cfg, Some(1 << 30), Some(&direct), || panic!("graph cannot fit")).unwrap();
    assert!(refused["graph"].contains("short by at least"), "{refused:?}");
    let refused = launch_checks(&cfg, card, Some(&direct), || Err("graph setup failed".into())).unwrap();
    assert_eq!(refused["graph"], "model 'graph': graph setup failed");
    assert!(!refused.contains_key("first"));
    publish(&registry, "trial", r#"{"id":"graph","context":4096}"#).unwrap();
    let why = launch_checks(&cfg, card, Some(&direct), || Err("graph setup failed".into())).unwrap_err();
    assert!(why.contains("model registry: model 'graph': graph setup failed"), "{why}");
    assert_eq!(fs::read_to_string(registry.join("active")).unwrap(), saved);
    assert_eq!(environment(), before);
}

#[test]
fn a_refused_alias_blocks_additions_removals_and_reordered_overrides_only_for_that_alias() {
    use crate::server::registry::check_changes;
    let refused = Refusals::from([("first".into(), "does not fit".into())]);
    let first = r#"{"id":"first","context":2048}"#;
    let second = r#"{"id":"first","context":4096}"#;
    let other = r#"{"id":"other","context":4096}"#;
    let check = |old: &str, trial: &str| check_changes(old, trial, &refused);
    assert!(check("", first).unwrap_err().contains("does not fit"));
    assert!(check(first, "").is_err());
    let head = r#"{"head":"new.dfusion","id":"First"}"#;
    assert!(check("", head).is_err());
    assert!(check(head, "").is_err());
    assert!(check(&format!("{first}\n{second}"), first).is_err());
    assert!(check(&format!("{first}\n{second}"), &format!("{second}\n{first}")).is_err());
    assert_eq!(check(&format!("stale\n{first}"), &format!("{other}\n{first}")), Ok(()));
    assert_eq!(check(&format!("{first}\n{other}"), first), Ok(()));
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

#[test]
fn a_choice_loads_at_the_start_that_tries_its_change_and_a_persons_model_at_the_others() {
    let (base, _model, _) = setup("registry-first");
    let pick = |model: &str| Pick { model: model.into(), disabled: 5, client: "tab-7".into(), person: true };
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
    for bad in ["not json", "{}", r#"{"model":"last","disabled_taps":8}"#] {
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
}

#[test]
fn the_first_model_follows_a_remembered_one_that_failed_by_itself_and_nothing_else() {
    let e = build_embed_harness(&[("first", false, None), ("last", false, None)], 4096, 64, 1, Vec::new(), None);
    let state = &e.h.state;
    let never = || false;
    let fail = || state.ensure_loaded_using(1, true, &never, &never, |_| Err("broken".into())).unwrap_err();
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
            let ended = state.ensure_loaded_using(1, true, &never, &never, |cfg| {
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
    let person = |model: &str| Pick { model: model.into(), disabled: 0, client: String::new(), person: true };
    let broken = |state: &AppState| state.ensure_loaded_using(1, true, &|| false, &|| false, |_| Err("broken".into())).unwrap_err();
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

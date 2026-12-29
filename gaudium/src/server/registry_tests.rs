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
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test, "--nocapture"])
            .env_clear()
            .env("REGISTRY_GRAPH_CHILD", "1")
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
    // Synthetic Qwen4 metadata without a PLE table. The graph planner
    // reads the headers and fingerprints the kernels without executing them.
    crate::engine::qwen4::direct::fp8_request(&model.0);
    let config = model.0.join("config.json");
    let text = fs::read_to_string(&config).unwrap().replace(r#""ple_layer_ids": [2]"#, r#""ple_layer_ids": []"#);
    fs::write(config, text).unwrap();
    fs::write(model.0.join("model.safetensors"), b"\x02\0\0\0\0\0\0\0{}").unwrap();
    fs::write(model.0.join("libgaudium_tpc.so"), []).unwrap();
    let mappings = all_elf_mappings();
    let environment = || std::env::vars_os().collect::<BTreeMap<_, _>>();
    let before = environment();
    let graph = entry("graph", &model.0);
    let card = context::capacity(&cfg).unwrap();
    assert!(card.is_some());
    let route = Route::Q3Batch { h6: "unused".into(), profile: None, bytes: 1, beside: None };
    let direct = Comparison::Aliases([("first".into(), route)].into());

    // Fail after resolving glue. A bad trial is rejected and a stale
    // accepted entry is skipped before the Direct owner can calibrate.
    publish(&base.0, "pending", &graph).unwrap();
    let why = restore_from(&mut cfg.clone(), &base.0).unwrap_err();
    assert!(why.contains("required kernel ELF"), "{why}");
    publish(&base.0, "active", &graph).unwrap();
    assert_eq!(restore_from(&mut cfg, &base.0), Ok(false));
    assert_eq!(ids(&cfg), ["first"]);
    assert!(launch_checks(&cfg, card, Some(&direct), || panic!("Direct needs no glue")).unwrap().is_empty());
    assert_eq!(environment(), before);

    for (_, file) in &mappings {
        fs::write(model.0.join(file), []).unwrap();
    }
    publish(&base.0, "active", &format!("{graph}\n{{\"id\":\"graph\",\"context\":4096}}")).unwrap();
    assert_eq!(restore_from(&mut cfg, &base.0), Ok(false));
    assert_eq!(ids(&cfg), ["first", "graph"]);
    assert_eq!(cfg.per_model.iter().find(|(id, _)| id == "graph").unwrap().1.max_ctx, Some(4096));
    assert_eq!(context::check(&cfg, "graph"), Ok(None));
    assert!(!KernelEnv::server_configured_for(&model.0));
    assert_eq!(environment(), before);

    // The HBM check still runs before setup. A graph that fits must reach
    // setup, and a setup error must stop even a lazy server.
    let refused = launch_checks(&cfg, Some(1 << 30), Some(&direct), || panic!("graph cannot fit")).unwrap();
    assert!(refused["graph"].contains("short by at least"), "{refused:?}");
    let why = launch_checks(&cfg, card, Some(&direct), || Err("graph setup failed".into())).unwrap_err();
    assert_eq!(why, "graph setup failed");
    assert_eq!(environment(), before);
}

#[test]
fn final_workspace_refusal_blocks_only_a_new_registry_change() {
    use crate::server::registry::commit_trial;
    let (base, model, _) = setup("registry-workspace");
    let graph = entry("graph", &model.0);
    let refused = Refusals::from([("graph".into(), "cached workspace does not fit".into())]);
    let commit = |trial: &str| {
        publish(&base.0, "trial", trial).unwrap();
        commit_trial(&base.0, &refused)
    };
    assert!(commit(&graph).unwrap_err().contains("cached workspace"));
    assert!(!base.0.join("active").exists());

    publish(&base.0, "active", &graph).unwrap();
    assert!(commit(&format!("{graph}\n{{\"id\":\"graph\",\"context\":8192}}")).is_err());
    assert_eq!(fs::read_to_string(base.0.join("active")).unwrap(), graph);
    let other = format!("{graph}\n{{\"id\":\"first\",\"context\":4096}}");
    commit(&other).unwrap();
    assert_eq!(fs::read_to_string(base.0.join("active")).unwrap(), other);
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

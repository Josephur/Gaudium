//! `POST /gaudium/patch` with weights for a Direct model: a load with other weights, through the real
//! HTTP and load paths. The mock engine stands in for the card.
use super::*;
use crate::safetensors::SafetensorsStore;

const TENSORS: [&str; 2] = ["norm.weight", "layers.0.input_layernorm.weight"];

/// A served Direct model `edited` in a folder with two tensors of ones.
fn served(name: &str) -> (Harness, PathBuf) {
    let root = std::env::temp_dir().join(format!("gaudium-weights-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    let dir = root.join("model");
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("config.json"), HARNESS_CONFIG).unwrap();
    std::fs::write(dir.join("tokenizer.json"), crate::tokenizer::test_tokenizer_json(HARNESS_TOKENS)).unwrap();
    let prefix = ModelSpec::from_config_json(HARNESS_CONFIG).unwrap().text_prefix;
    let one = |(i, name): (usize, &&str)| format!(r#""{prefix}{name}":{{"dtype":"BF16","shape":[2],"data_offsets":[{},{}]}}"#, 4 * i, 4 * i + 4);
    let head = format!("{{{}}}", TENSORS.iter().enumerate().map(one).collect::<Vec<_>>().join(","));
    let ones = [0x80u8, 0x3f].repeat(4);
    std::fs::write(dir.join("model.safetensors"), [&(head.len() as u64).to_le_bytes(), head.as_bytes(), &ones].concat()).unwrap();
    let mut h = harness_with(None, Some((dir, 100_000.)));
    let state = Arc::get_mut(&mut h.state).unwrap();
    state.models[0].id = "edited".into();
    state.cfg.cache_dir = Some(root.join("cache"));
    let route = direct::Route::Glimmer { h6: "unused".into(), profile: None, bytes: 1, beside: None };
    state.comparison = Some(direct::Comparison::Aliases([("edited".into(), route)].into()));
    (h, root)
}

/// The first value of both tensors in what the resident engine was loaded from, and the name in use.
fn loaded(h: &Harness) -> ([f32; 2], Option<String>) {
    let slot = h.state.slot.lock().unwrap();
    assert!(slot.engine.is_some());
    let view = slot.weight_selection.view.as_ref();
    let store = SafetensorsStore::open(view.map_or(h.state.models[0].dir.as_path(), |v| v.dir())).unwrap();
    let prefix = &h.state.models[0].spec.text_prefix;
    let first = |name: &str| {
        let b = store.tensor_bytes(&format!("{prefix}{name}")).unwrap().unwrap();
        crate::fp8::bf16_to_f32(u16::from_le_bytes([b[0], b[1]]))
    };
    (TENSORS.map(first), slot.weight_selection.selection.name.clone())
}

fn folders(root: &Path) -> usize {
    std::fs::read_dir(root.join("cache")).map_or(0, |d| d.count())
}

fn select(h: &Harness, name: &str) -> (u16, String) {
    h.post("/gaudium/patch", &format!(r#"{{"weights":{{"name":{name}}}}}"#))
}

#[test]
fn a_direct_model_is_loaded_with_each_selection_and_undo_is_its_checkpoint() {
    let (h, root) = served("switch");
    // not resident yet
    assert_eq!(select(&h, r#""double""#).0, 409);
    assert_eq!(h.chat("").0, 200);
    assert_eq!((loaded(&h), folders(&root)), (([1., 1.], None), 0));
    for (name, values) in [(r#""double""#, [2., 1.]), (r#""other""#, [1., 2.])] {
        let (code, body) = select(&h, name);
        assert_eq!(code, 200, "{body}");
        let props = h.get("/props").1;
        assert!(body.contains(&format!(r#""name":{name},"strength":1"#)) && props.contains(&format!(r#""name":{name},"strength":1"#)), "{body} {props}");
        assert_eq!((loaded(&h).0, folders(&root)), (values, 1));
        assert_eq!(h.chat("").0, 200);
    }
    // the same once more is no load
    let since = h.state.slot.lock().unwrap().since;
    assert_eq!(select(&h, r#""other""#).0, 200);
    assert_eq!(h.state.slot.lock().unwrap().since, since);
    // a park closes the engine and its folder; the next load has the selection
    h.state.park(false, "test").unwrap();
    assert_eq!(folders(&root), 0);
    h.state.ensure_loaded(0, true).unwrap();
    assert_eq!((loaded(&h), folders(&root)), (([1., 2.], Some("other".into())), 1));
    assert_eq!(select(&h, "null").0, 200);
    assert_eq!((loaded(&h), folders(&root)), (([1., 1.], None), 0));
    let _ = std::fs::remove_dir_all(&root);
}

#[test]
fn a_change_of_weights_never_touches_an_engine_at_work_or_one_it_cannot_replace() {
    let (h, root) = served("refused");
    assert_eq!(h.chat("").0, 200);
    assert_eq!(select(&h, r#""double""#).0, 200);
    let since = h.state.slot.lock().unwrap().since;
    // a request runs
    h.state.slot.lock().unwrap().active_requests = 1;
    assert_eq!(select(&h, r#""other""#).0, 409);
    h.state.slot.lock().unwrap().active_requests = 0;
    // the checkpoint has no such tensor
    let (code, body) = select(&h, r#""absent""#);
    assert!(code == 400 && body.contains("no tensor"), "{code} {body}");
    assert_eq!((loaded(&h), folders(&root)), (([2., 1.], Some("double".into())), 1));
    assert_eq!(h.state.slot.lock().unwrap().since, since);
    // a load that fails leaves no folder, and the next one has the former weights
    let tokenizer = h.state.models[0].dir.join("tokenizer.json");
    let kept = std::fs::read(&tokenizer).unwrap();
    std::fs::remove_file(&tokenizer).unwrap();
    let (code, body) = select(&h, r#""other""#);
    assert!(code == 500 && body.contains("former"), "{code} {body}");
    assert_eq!(folders(&root), 0);
    std::fs::write(&tokenizer, kept).unwrap();
    assert_eq!(h.chat("").0, 200);
    assert_eq!((loaded(&h), folders(&root)), (([2., 1.], Some("double".into())), 1));
    let _ = std::fs::remove_dir_all(&root);
}

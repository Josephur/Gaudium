//! Tests of the folder with edited weights.

use super::*;
use crate::safetensors::SafetensorsStore;

/// A checkpoint of two files with a matrix, a stack of two and one in FP8.
struct Model(PathBuf);

impl Drop for Model {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn shard(tensors: &[(&str, &str, &str, &[u8])]) -> Vec<u8> {
    let (mut head, mut data) = (Vec::new(), Vec::new());
    for (name, dtype, shape, bytes) in tensors {
        head.push(format!("\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":{shape},\"data_offsets\":[{},{}]}}", data.len(), data.len() + bytes.len()));
        data.extend_from_slice(bytes);
    }
    let head = format!("{{{}}}", head.join(","));
    [&(head.len() as u64).to_le_bytes(), head.as_bytes(), &data].concat()
}

fn bf16(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| crate::fp8::f32_to_bf16_rne(*x).to_le_bytes()).collect()
}

const CONFIG: &str = r#"{"architectures":["Qwen3ForCausalLM"],"model_type":"qwen3","hidden_size":2560,"intermediate_size":9728,"num_hidden_layers":2,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"vocab_size":151936,"rms_norm_eps":1e-6,"rope_theta":1000000,"tie_word_embeddings":false}"#;

impl Model {
    fn new(name: &str, indexed: bool) -> Self {
        let root = std::env::temp_dir().join(format!("view-test-{}-{name}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let m = Self(root);
        fs::create_dir_all(m.dir()).unwrap();
        fs::create_dir_all(m.0.join("M-gaudium-pc")).unwrap();
        fs::write(m.0.join("M-gaudium-pc/act_scales_lc.txt"), "table").unwrap();
        fs::write(m.dir().join("config.json"), CONFIG).unwrap();
        let (a, s, q) = (bf16(&[1., 2., 3., 4.]), bf16(&[1., 1., 2., 2.]), [1u8, 2, 3, 4]);
        let first = [("model.layers.0.a.weight", "BF16", "[2,2]", &a[..]), ("model.layers.1.a.weight", "BF16", "[2,2]", &a[..])];
        let rest = [("model.layers.0.experts", "BF16", "[2,1,2]", &s[..]), ("model.layers.0.f.weight", "F8_E4M3", "[2,2]", &q[..])];
        if indexed {
            fs::write(m.dir().join("1.safetensors"), shard(&first)).unwrap();
            fs::write(m.dir().join("2.safetensors"), shard(&rest)).unwrap();
            let map: Vec<String> = first.iter().map(|t| (t.0, 1)).chain(rest.iter().map(|t| (t.0, 2))).map(|(n, f)| format!("\"{n}\":\"{f}.safetensors\"")).collect();
            fs::write(m.dir().join(INDEX), format!("{{\"weight_map\":{{{}}}}}", map.join(","))).unwrap();
        } else {
            fs::write(m.dir().join("model.safetensors"), shard(&[first, rest].concat())).unwrap();
        }
        m
    }
    fn dir(&self) -> PathBuf {
        self.0.join("M")
    }
    fn view(&self, edits: &Edits) -> Result<Option<View>, String> {
        View::new(&self.dir(), edits, &self.0.join("place"))
    }
}

fn edit(text: &str) -> Arc<Patch> {
    Arc::new(Patch::parse(&format!(r#"{{"format":"gaudium-patch-1","name":"demo","weights":[{text}]}}"#)).unwrap())
}

fn values(dir: &Path, name: &str) -> Vec<f32> {
    let store = SafetensorsStore::open(dir).unwrap();
    let bytes = store.tensor_bytes(name).unwrap().unwrap();
    bytes.as_chunks::<2>().0.iter().map(|b| crate::fp8::bf16_to_f32(u16::from_le_bytes(*b))).collect()
}

#[test]
fn an_edited_checkpoint_reads_like_the_checkpoint_but_for_its_edits() {
    for indexed in [true, false] {
        let m = Model::new(&format!("reads-{indexed}"), indexed);
        let before: Vec<_> = fs::read_dir(m.dir()).unwrap().flatten().map(|e| (e.file_name(), fs::read(e.path()).unwrap())).collect();
        let twice = edit(r#"{"tensor":"layers.0.a.weight","op":"scale","value":2}"#);
        let stack = edit(r#"{"tensor":"model.layers.0.experts","op":"add","value":1,"stack":[1,2]}"#);
        let v = m.view(&vec![(twice.clone(), 1.), (twice.clone(), 0.5), (stack, 1.)]).unwrap().unwrap();
        assert!(is_edited(&v.dir) && !is_edited(&m.dir()));
        assert_eq!(v.dir.file_name().unwrap(), "M");
        assert_eq!(values(&v.dir, "model.layers.0.a.weight"), [3., 6., 9., 12.]);
        assert_eq!(values(&v.dir, "model.layers.0.experts"), [1., 1., 3., 3.]);
        assert_eq!(values(&v.dir, "model.layers.1.a.weight"), [1., 2., 3., 4.]);
        let store = SafetensorsStore::open(&v.dir).unwrap();
        assert_eq!(store.names(), SafetensorsStore::open(m.dir()).unwrap().names());
        assert_eq!(store.tensor_bytes("model.layers.0.f.weight").unwrap().unwrap(), [1, 2, 3, 4]);
        assert_eq!(fs::read_to_string(default_fp8_dir(&v.dir).join("act_scales_lc.txt")).unwrap(), "table");
        // the checkpoint and what lies beside it stay as they were
        let root = v._root.path().to_path_buf();
        drop((store, v));
        assert!(!root.exists());
        for (name, bytes) in before {
            assert!(fs::read(m.dir().join(name)).unwrap() == bytes);
        }
        assert!(m.0.join("M-gaudium-pc/act_scales_lc.txt").is_file());
    }
}

#[test]
fn an_edited_checkpoint_has_an_identity_that_only_its_edits_change() {
    let m = Model::new("identity", true);
    let id = |edits: Edits| {
        let v = m.view(&edits).unwrap();
        let mut h = Sha256::new();
        crate::checkpoint_id::hash_checkpoint(&mut h, v.as_ref().map_or(&m.dir(), |v| &v.dir)).unwrap();
        h.finalize_hex()
    };
    let p = edit(r#"{"tensor":"layers.0.a.weight","op":"scale","value":2}"#);
    // (a value that BF16 rounds away is still another edit)
    let q = edit(r#"{"tensor":"layers.0.a.weight","op":"scale","value":2.0000001}"#);
    let all = [id(vec![]), id(vec![(p.clone(), 1.)]), id(vec![(p.clone(), 0.5)]), id(vec![(q, 1.)])];
    assert_eq!(all[1], id(vec![(p, 1.)]));
    for (i, a) in all.iter().enumerate() {
        assert!(all[..i].iter().all(|b| a != b));
    }
}

#[test]
fn an_edit_the_checkpoint_does_not_take_is_refused_and_leaves_nothing() {
    let m = Model::new("refused", true);
    for (text, why) in [
        (r#"{"tensor":"layers.0.missing","op":"zero"}"#, "no tensor"),
        (r#"{"tensor":"layers.{0..2}.a.weight","op":"zero"}"#, "outside 2 layers"),
        (r#"{"tensor":"layers.0.f.weight","op":"zero"}"#, "F8_E4M3"),
        (r#"{"tensor":"layers.0.a.weight","op":"zero","rows":[1,3]}"#, "slice outside"),
        (r#"{"tensor":"layers.0.a.weight","op":"zero","stack":[0,1]}"#, "'stack' is for"),
        (r#"{"tensor":"layers.0.experts","op":"zero","stack":[1,3]}"#, "holds 2 matrices"),
        (r#"{"tensor":"layers.0.a.weight","op":"add","value":[1,2,3]}"#, "4 elements"),
    ] {
        let p = edit(text);
        assert!(check(&m.dir(), &p).unwrap_err().contains(why), "{text}");
        assert!(m.view(&vec![(p, 1.)]).unwrap_err().contains(why), "{text}");
    }
    let large = edit(r#"{"tensor":"layers.0.a.weight","op":"scale","value":3e38}"#);
    check(&m.dir(), &large).unwrap();
    assert!(m.view(&vec![(large, 1.)]).unwrap_err().contains("overflows"));
    assert_eq!(fs::read_dir(m.0.join("place")).unwrap().count(), 0);
}

#[test]
fn a_folder_left_by_a_process_that_ended_goes_and_one_in_use_stays() {
    let m = Model::new("left", true);
    let p: Edits = vec![(edit(r#"{"tensor":"layers.0.a.weight","op":"zero"}"#), 1.)];
    let used = m.view(&p).unwrap().unwrap();
    let left = m.0.join("place").join(format!("{PREFIX}1-0"));
    fs::create_dir_all(left.join("M")).unwrap();
    fs::write(left.join(own_files::LOCK), "").unwrap();
    let other = m.0.join("place/other");
    fs::create_dir(&other).unwrap();
    let again = m.view(&p).unwrap().unwrap();
    assert!(!left.exists() && other.exists() && used.dir.exists() && used.dir != again.dir);
}

#[test]
fn a_direct_load_gets_a_folder_and_no_patch() {
    let m = Model::new("load", true);
    let live = edit(r#"{"tensor":"layers.1.a.weight","op":"scale","value":2}"#);
    let mut cfg = EngineConfig::new(m.dir(), "kernels".into());
    cfg.cache_dir = Some(m.0.join("place"));
    cfg.live_patches = vec![live.clone()];
    let off = Selection::default();
    let (plain, none) = direct(&cfg, &off, None).unwrap();
    assert!(none.is_none() && plain.live_patches.is_empty() && plain.model_dir == m.dir());
    let on = Selection { name: Some(live.name.clone()), strength: 0.5 };
    let ready = m.view(&edits_of(None, &cfg.live_patches, &on).unwrap()).unwrap().unwrap();
    let at = ready.dir.clone();
    let (edited, view) = direct(&cfg, &on, Some(ready)).unwrap();
    assert_eq!((edited.model_dir, view.unwrap().dir.clone()), (at.clone(), at));
    // one made for other edits is not taken
    let other = m.view(&vec![(live, 1.)]).unwrap().unwrap();
    let (edited, _view) = direct(&cfg, &on, Some(other)).unwrap();
    assert_eq!(values(&edited.model_dir, "model.layers.1.a.weight"), [1.5, 3., 4.5, 6.]);
    assert!(direct(&cfg, &Selection { name: Some("none".into()), strength: 1. }, None).is_err());
}

#[test]
fn edited_weights_start_only_where_they_fit() {
    let gib = 1u64 << 30;
    assert!(room(gib, 2 * gib).is_ok() && room(0, gib).is_ok());
    assert!(room(gib, 2 * gib - 1).unwrap_err().contains("1.00 GiB"));
    assert!(room(u64::MAX, u64::MAX).is_err());
}

#[test]
fn a_range_of_layers_finds_the_tensors_of_an_inkling_2_checkpoint() {
    let m = Model::new("inkling", false);
    fs::write(m.dir().join("config.json"), crate::engine::inkling2::vision::tests::CONFIG).unwrap();
    let a = bf16(&[1., 2., 3., 4.]);
    let names = ["model.llm.layers.0.attn.wo_ud.weight", "model.llm.layers.1.attn.wo_ud.weight"];
    fs::write(m.dir().join("model.safetensors"), shard(&names.map(|n| (n, "BF16", "[2,2]", &a[..])))).unwrap();
    for tensor in ["layers.{0..1}.attn.wo_ud.weight", "model.llm.layers.{0..1}.attn.wo_ud.weight"] {
        let v = m.view(&vec![(edit(&format!(r#"{{"tensor":"{tensor}","op":"scale","value":2}}"#)), 1.)]).unwrap().unwrap();
        assert!(names.iter().all(|n| values(&v.dir, n) == [2., 4., 6., 8.]), "{tensor}");
    }
}

//! Tests of weight patches: selectors, bounds and order.

use super::*;

fn patch(edits: &str) -> Result<Patch, String> {
    Patch::parse(&format!(
        r#"{{"format":"gaudium-patch-1","name":"demo","weights":[{edits}]}}"#
    ))
}

fn apply(op: &str, input: &[f32], dose: f64) -> Result<Vec<f32>, String> {
    let p = patch(&format!(r#"{{"tensor":"x",{op}}}"#))?;
    let mut bytes: Vec<_> = input
        .iter()
        .flat_map(|&x| f32_to_bf16_rne(x).to_le_bytes())
        .collect();
    p.edits[0].apply(&mut bytes, &[2, 3], dose)?;
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| bf16_to_f32(u16::from_le_bytes(b)))
        .collect())
}

#[test]
fn host_references_in_checkpoint_order() {
    let src = [1., 2., 3., 4., 5., 6.];
    let run = |op| apply(op, &src, 1.).unwrap();
    assert_eq!(run(r#""op":"zero","rows":[1,2]"#), [1., 2., 3., 0., 0., 0.]);
    assert_eq!(
        run(r#""op":"scale","value":-2,"cols":[1,3]"#),
        [1., -4., -6., 4., -10., -12.]
    );
    assert_eq!(
        run(r#""op":"add","value":[2,1],"cols":[0,1]"#),
        [3., 2., 3., 5., 5., 6.]
    );
    assert_eq!(
        run(r#""op":"replace","value":-4,"strength":0.5"#),
        [-1.5, -1., -0.5, 0., 0.5, 1.]
    );
    // [1,2;3,4] times [1,0,2;2,-1,3] gives [5,-2,8;11,-4,18].
    assert_eq!(
        run(r#""op":"low_rank_add","strength":0.5,"rank":2,"a":[1,2,3,4],"b":[1,0,2,2,-1,3]"#),
        [3.5, 1., 7., 9.5, 3., 15.]
    );
    // Removing the difference of the rows gives their pairwise average.
    assert_eq!(
        run(r#""op":"project_out","direction":[2,-2]"#),
        [2.5, 3.5, 4.5, 2.5, 3.5, 4.5]
    );
    let p = apply(
        r#""op":"project_out","direction":[1,1],"preserve_norm":true"#,
        &[3., 4., 0., 0., 4., 0.],
        1.,
    )
    .unwrap();
    assert_eq!(p, [5., 0., 0., -4., 0., 0.]);
    assert_eq!(
        apply(
            r#""op":"project_out","direction":[1,0],"strength":0.5"#,
            &src,
            0.5
        )
        .unwrap(),
        [0.75, 1.5, 2.25, 4., 5., 6.]
    );
}

#[test]
fn all_bounds_and_operands_are_checked() {
    for op in [
        r#""op":"unknown""#,
        r#""op":"zero","rows":[1,1]"#,
        r#""op":"zero","cols":[0,4]"#,
        r#""op":"zero","rows":[-1,2]"#,
        r#""op":"add","value":[1,2]"#,
        r#""op":"replace","value":"AACAfw==""#,
        r#""op":"replace","value":"AA==""#,
        r#""op":"scale","value":3e38"#,
        r#""op":"project_out","direction":[1]"#,
        r#""op":"project_out","direction":[0,0]"#,
        r#""op":"project_out","direction":[1,0],"preserve_norm":true"#,
        r#""op":"low_rank_add","rank":9223372036854775807,"a":[1],"b":[1]"#,
        r#""op":"scale","value":0,"value":1"#,
        r#""op":"zero","col":[0,1]"#,
    ] {
        assert!(apply(op, &[2.; 6], 1.).is_err(), "{op}");
    }
    let p = patch(r#"{"tensor":"x","op":"zero"}"#).unwrap();
    for shape in [&[1, 1, 1][..], &[u64::MAX, 2], &[100]] {
        assert!(p.edits[0].apply(&mut [0; 2], shape, 1.).is_err())
    }
    assert!(patch("").is_err());
    assert!(Patch::parse(r#"{"format":"gaudium-patch-1","name":"x","weights":[{"op":"zero","tensor":"x"}],"steer":{}}"#).is_err());
}

#[test]
fn inclusive_layer_ranges_preserve_manifest_order_and_exact_names() {
    let p=patch(r#"{"tensor":"model.language_model.layers.{0..2}.x","op":"scale","value":2},{"tensor":"layers.1.x","op":"add","value":1}"#).unwrap();
    let m = p.resolve("model.language_model.", 3).unwrap();
    assert_eq!(m.len(), 3);
    let mut b = 1f32.to_bits().to_le_bytes()[2..].to_vec();
    for e in &m["layers.1.x"] {
        e.apply(&mut b, &[], 1.).unwrap()
    }
    assert_eq!(b, 3f32.to_bits().to_le_bytes()[2..]);
    assert!(p.resolve("model.language_model.", 2).is_err());
}

#[test]
fn defaults_model_overrides_and_unsupported_modes() {
    let mut opts = Options::default();
    let sample = || Arc::new(patch(r#"{"tensor":"x","op":"zero"}"#).unwrap());
    opts.files.insert(None, sample());
    let local = sample();
    opts.files.insert(Some("local".into()), local.clone());
    assert!(Arc::ptr_eq(&local, &opts.for_model(Some("local")).unwrap()));
    assert!(!Arc::ptr_eq(
        &local,
        &opts.for_model(Some("other")).unwrap()
    ));
    assert!(opts.validate_server(&[], &[], false, false).is_err());
    assert!(opts.install(Some("--generate")).is_err());
}

#[test]
fn live_files_are_opt_in_and_per_model_and_undo_is_explicit() {
    let mut o = Options::default();
    let dir = std::env::temp_dir().join(format!("patch-test-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let mut take = |model: &str, name: &str| {
        let f = dir.join(format!("{name}.json"));
        std::fs::write(&f,format!(r#"{{"format":"gaudium-patch-1","name":"{name}","weights":[{{"op":"zero","tensor":"x"}}]}}"#)).unwrap();
        let mut args = vec![
            "gaudium".into(),
            LIVE.into(),
            format!("{model}{}", f.display()),
            "--serve".into(),
        ];
        o.take_one(&mut args)
    };
    assert_eq!(take("", "default"), Ok(true));
    assert_eq!(take("m=", "own"), Ok(true));
    assert_eq!(take("m=", "own"), Ok(true));
    // (taking reads no file: a start that only asks for help has none to find)
    assert_eq!(take("m=", "absent"), Ok(true));
    std::fs::remove_file(dir.join("absent.json")).unwrap();
    assert!(o.live.is_empty());
    assert!(o.read().unwrap_err().contains("duplicate patch name 'own'"));
    o.named = vec![(LIVE, None, dir.join("absent.json").display().to_string())];
    assert!(o.read().unwrap_err().contains("absent.json"));
    std::fs::remove_dir_all(dir).unwrap();
    assert_eq!(o.live_for("m")[0].name, "own");
    assert_eq!(o.live_for("other")[0].name, "default");
    assert!(o.install(Some("--generate")).is_err());
    let select = |s| Selection::parse(&parse_json(s).unwrap());
    assert_eq!(
        select(r#"{"weights":{"name":null}}"#).unwrap(),
        Selection::default()
    );
    assert_eq!(
        select(r#"{"weights":{"name":"own"}}"#).unwrap().strength,
        1.
    );
    for malformed in [
        r#"{"weights":{}}"#,
        r#"{"weights":{"name":"own","strength":-0.01}}"#,
        r#"{"weights":{"name":"own","strength":1.01}}"#,
        r#"{"weights":{"name":null,"strength":1}}"#,
        r#"{"weights":{"name":"own","file":"other"}}"#,
        r#"{"weights":{"name":"own"},"enabled":true}"#,
        r#"{"weights":{"name":"own","name":"other"}}"#,
    ] {
        assert!(select(malformed).is_err(), "{malformed}");
    }
}

/// The live patches of the server tests: only the model `edited` has any.
pub(super) fn served() -> Options {
    let patch = |name: &str, tensor: &str| {
        let text = format!(r#"{{"format":"gaudium-patch-1","name":"{name}","weights":[{{"tensor":"{tensor}","op":"scale","value":2}}]}}"#);
        Arc::new(Patch::parse(&text).unwrap())
    };
    let all = vec![patch("double", "norm.weight"), patch("other", "layers.0.input_layernorm.weight"), patch("absent", "layers.0.nothing.weight")];
    Options { live: [(Some("edited".into()), all)].into(), ..Default::default() }
}

//! Checks of the neutral graph (`gaudium_base::graph`): it needs no card crate, keeps the first
//! failure of a build, and is the one owner of the routed-expert wave helpers.

use std::path::{Path, PathBuf};

#[path = "support/function_body.rs"]
mod function_body;
#[path = "support/ownership_tokens.rs"]
mod ownership_tokens;
use function_body::function_body;
use ownership_tokens::{tokens, Tok};

fn collect_rs(path: &Path, out: &mut Vec<PathBuf>) {
    if path.is_file() {
        if path.extension().is_some_and(|e| e == "rs") {
            out.push(path.to_path_buf());
        }
        return;
    }
    for entry in std::fs::read_dir(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display())) {
        let p = entry.unwrap().path();
        if p.is_dir() {
            collect_rs(&p, out);
        } else if p.extension().is_some_and(|e| e == "rs") {
            out.push(p);
        }
    }
}

const WAVE_HELPERS: [&str; 5] = [
    "set_mme_wave",
    "mme_wave",
    "uses_mme_wave_rtr",
    "mme_wave_sections",
    "mme_wave_rtr_pair",
];

/// Count bodies with the five reserved helper names, regardless of receiver.
fn wave_definitions(source: &str) -> Vec<(&'static str, usize)> {
    let code = tokens(source);
    code.windows(2)
        .enumerate()
        .filter_map(|(i, pair)| match pair {
            [(Tok::Word(keyword), _), (Tok::Word(name), line)] if keyword == "fn" => {
                let helper = WAVE_HELPERS.into_iter().find(|helper| *helper == name)?;
                function_body(&code[i + 2..]).map(|_| (helper, *line))
            }
            _ => None,
        })
        .collect()
}

#[test]
fn wave_helpers_have_one_neutral_owner_across_workspace_sources() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    collect_rs(&root.join("src"), &mut files);
    for entry in std::fs::read_dir(root).unwrap() {
        let crate_root = entry.unwrap().path();
        if crate_root.join("Cargo.toml").is_file() {
            collect_rs(&crate_root.join("src"), &mut files);
        }
    }
    files.sort();

    let mut owners = std::collections::BTreeMap::<_, Vec<_>>::new();
    for file in files {
        let source = std::fs::read_to_string(&file).unwrap();
        let path = file.strip_prefix(root).unwrap();
        for (name, line) in wave_definitions(&source) {
            owners
                .entry(name)
                .or_default()
                .push((path.to_path_buf(), line));
        }
    }
    for name in WAVE_HELPERS {
        let definitions = owners.get(name).map_or(&[][..], Vec::as_slice);
        assert!(
            matches!(definitions, [(file, _)] if file.starts_with("base/src/graph")),
            "`{name}` must have one definition under base/src/graph, found {definitions:?}"
        );
    }
}

#[test]
fn wave_owner_scan_counts_definitions_instead_of_wrapper_uses() {
    let source = r##"
pub use base::mme_wave_rtr_pair;
fn build(builder: &mut GraphBuilder) { builder.mme_wave_rtr_pair(); }
// fn mme_wave_rtr_pair() {}
const EXAMPLE: &str = r#"fn mme_wave_rtr_pair() {}"#;
trait Wave {
    fn mme_wave_rtr_pair(&self);
    fn mme_wave(&self) -> bool { true }
}
impl Wrapper {
    fn /* a second implementation */ r#mme_wave_rtr_pair() {}
}
"##;
    assert_eq!(
        wave_definitions(source),
        vec![("mme_wave", 8), ("mme_wave_rtr_pair", 11)]
    );
}

#[test]
fn neutral_graph_builds_validates_and_keeps_the_first_failure() {
    use gaudium_base::graph::{
        ops::{as_param_bytes, u32_params, GemmParams},
        DataType, GraphBuilder, NodeId,
    };

    // Build a neutral graph using ONLY `gaudium_base::graph`.
    let build_neutral = || {
        let mut g = GraphBuilder::new("neutral_boundary_fixture");
        let (rtr_sec, meta_sec) = g.mme_wave_sections();
        let (rtr_in, rtr_out) = g.mme_wave_rtr_pair("L0_mme_rtr".into(), 32768);
        let meta = g.add_tensor_in_section("L0_mme_meta", DataType::Int32, &[8], meta_sec, 0);
        let x = g.add_persistent_tensor("x", DataType::Bf16, &[128, 4]);
        let w = g.add_persistent_tensor("L0_W_o", DataType::Bf16, &[128, 128]);
        let tmp = g.add_intermediate("tmp", DataType::Bf16, &[128, 4]);
        let y = g.add_persistent_tensor("y", DataType::Bf16, &[128, 4]);
        let n0 = g.op_gemm("gemm0", x, w, tmp, false, true);
        let n1 = g.add_node(
            "gaudium_moe_wave_plan",
            "plan0",
            &[tmp, rtr_in],
            &[rtr_out, meta, y],
            &u32_params(&[4, 32]),
        );
        g.add_dependency(n0, n1);
        g.add_dependencies(&[n0], &[n1]);
        assert_eq!(rtr_sec, g.persistent_places()[0].section);
        assert_eq!(g.node_attributes(n0), as_param_bytes(&GemmParams::new(false, true)));
        g
    };

    let neutral = build_neutral();
    assert!(neutral.validate().is_ok());
    assert_eq!(neutral.direct_dependencies().unwrap(), &[(NodeId(0), NodeId(1))]);

    // The first failure is the one that validation and every view report.
    let mut failed = neutral;
    failed.fail("first fault");
    failed.fail("second fault");
    assert_eq!(failed.build_error(), Some("first fault"));
    assert_eq!(
        failed.validate().unwrap_err(),
        "neutral_boundary_fixture: first fault"
    );
    assert_eq!(
        failed.checked_node_io_views().unwrap_err(),
        "neutral_boundary_fixture: first fault"
    );
    assert_eq!(
        failed.direct_dependencies().unwrap_err(),
        "neutral_boundary_fixture: first fault"
    );
}

#[test]
fn the_base_crate_does_not_depend_on_the_card_crate() {
    let base = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("base/Cargo.toml")).unwrap();
    assert!(!base.contains("gaudium-card"));
}

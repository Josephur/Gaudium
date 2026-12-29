//! Compile-time and source-level boundary checks for the device-independent neutral graph owner
//! (`gaudium_base::graph`) vs Synapse recipe compilation (`gaudium_card::synapse::graph`).

use std::path::{Path, PathBuf};

#[path = "support/ownership_tokens.rs"]
mod ownership_tokens;
use ownership_tokens::{tokens, Tok};

/// Strip Rust line/block comments and string literals so source boundary scans inspect only code.
fn strip_comments_and_strings(src: &str) -> String {
    let b = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    while i < b.len() {
        let rest = &b[i..];
        if rest.starts_with(b"//") {
            i += rest.iter().position(|&c| c == b'\n').unwrap_or(rest.len());
        } else if rest.starts_with(b"/*") {
            let mut depth = 1usize;
            i += 2;
            while depth > 0 && i < b.len() {
                if b[i..].starts_with(b"/*") {
                    depth += 1;
                    i += 2;
                } else if b[i..].starts_with(b"*/") {
                    depth -= 1;
                    i += 2;
                } else {
                    if b[i] == b'\n' {
                        out.push('\n');
                    }
                    i += 1;
                }
            }
        } else if b[i] == b'"' {
            out.push(' ');
            i += 1;
            while i < b.len() && b[i] != b'"' {
                if b[i] == b'\\' {
                    i += 2;
                } else {
                    if b[i] == b'\n' {
                        out.push('\n');
                    }
                    i += 1;
                }
            }
            if i < b.len() {
                i += 1;
            }
        } else {
            out.push(b[i] as char);
            i += 1;
        }
    }
    out
}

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

fn wave_declarations(source: &str) -> Vec<(&'static str, usize)> {
    tokens(source)
        .windows(2)
        .filter_map(|pair| match pair {
            [(Tok::Word(keyword), _), (Tok::Word(name), line)] if keyword == "fn" => {
                WAVE_HELPERS
                    .into_iter()
                    .find(|helper| *helper == name)
                    .map(|helper| (helper, *line))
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
        for (name, line) in wave_declarations(&source) {
            owners.entry(name).or_default().push((path.to_path_buf(), line));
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
impl Wrapper {
    fn /* a second implementation */ r#mme_wave_rtr_pair() {}
}
"##;
    assert_eq!(wave_declarations(source), vec![("mme_wave_rtr_pair", 7)]);
}

#[test]
fn neutral_graph_builds_validates_and_matches_synapse_wrapper_without_card_runtime() {
    use gaudium_base::graph::{
        ops::{as_param_bytes, u32_params, GemmParams},
        DataType, GraphBuilder, NodeId,
    };

    // Build a neutral graph using ONLY `gaudium_base::graph` (no `gaudium_card::synapse`).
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

    // Build the exact same graph through the Synapse compatibility wrapper directly.
    let mut direct_syn = gaudium_card::synapse::graph::GraphBuilder::new("neutral_boundary_fixture");
    let (_, meta_sec) = direct_syn.mme_wave_sections();
    let (rtr_in, rtr_out) = direct_syn.mme_wave_rtr_pair("L0_mme_rtr".into(), 32768);
    let meta = direct_syn.add_tensor_in_section(
        "L0_mme_meta",
        gaudium_card::synapse::ffi::SynDataType::Int32,
        &[8],
        meta_sec,
        0,
    );
    let x = direct_syn.add_persistent_tensor(
        "x",
        gaudium_card::synapse::ffi::SynDataType::Bf16,
        &[128, 4],
    );
    let w = direct_syn.add_persistent_tensor(
        "L0_W_o",
        gaudium_card::synapse::ffi::SynDataType::Bf16,
        &[128, 128],
    );
    let tmp = direct_syn.add_intermediate(
        "tmp",
        gaudium_card::synapse::ffi::SynDataType::Bf16,
        &[128, 4],
    );
    let y = direct_syn.add_persistent_tensor(
        "y",
        gaudium_card::synapse::ffi::SynDataType::Bf16,
        &[128, 4],
    );
    let n0 = direct_syn.op_gemm("gemm0", x, w, tmp, false, true);
    let n1 = direct_syn.add_node(
        "gaudium_moe_wave_plan",
        "plan0",
        &[tmp, rtr_in],
        &[rtr_out, meta, y],
        &gaudium_card::synapse::ops::u32_params(&[4, 32]),
    );
    direct_syn.add_dependency(n0, n1);
    direct_syn.add_dependencies(&[n0], &[n1]);

    // Wrapping the neutral owner produces identical layout, views, and Synapse recipe fingerprint.
    let wrapped = gaudium_card::synapse::graph::GraphBuilder::from_graph(neutral.clone());
    assert_eq!(wrapped.persistent_places(), direct_syn.persistent_places());
    assert_eq!(wrapped.persistent_tensor_specs(), direct_syn.persistent_tensor_specs());
    assert_eq!(wrapped.all_tensor_specs(), direct_syn.all_tensor_specs());
    assert_eq!(wrapped.node_io_views(), direct_syn.node_io_views());
    assert_eq!(
        wrapped.fingerprint("fixture-driver"),
        direct_syn.fingerprint("fixture-driver")
    );

    // First-failure semantics are preserved identically across neutral validation and views.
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
fn base_graph_owner_and_direct_planners_respect_compile_time_boundary() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));

    // 1. Crate boundary: `gaudium-base` must never depend on `gaudium-card`.
    let base_toml = std::fs::read_to_string(manifest_dir.join("base/Cargo.toml")).unwrap();
    assert!(
        !base_toml.contains("gaudium-card"),
        "gaudium-base must stay device-independent and never depend on gaudium-card"
    );

    // 2. Single owner: the old duplicate `card/src/synapse/graph/builder.rs` is gone.
    assert!(
        !manifest_dir.join("card/src/synapse/graph/builder.rs").exists(),
        "neutral graph builder must have one owner in gaudium-base"
    );

    // 3. `gaudium/base/src/graph/` and `base/src/fp8_names.rs` must not name Synapse runtime types.
    let mut base_files = Vec::new();
    collect_rs(&manifest_dir.join("base/src/graph"), &mut base_files);
    collect_rs(&manifest_dir.join("base/src/fp8_names.rs"), &mut base_files);
    assert!(base_files.len() >= 5, "expected neutral graph source files");
    let forbidden_in_base = [
        "gaudium_card",
        "SynapseApi",
        "SynGraphHandle",
        "SynRecipeHandle",
        "HpuDevice",
        "CompiledRecipe",
        "PreparedLaunch",
        "RecipeCache",
        "live_report",
        "libSynapse",
    ];
    for file in &base_files {
        let code = strip_comments_and_strings(&std::fs::read_to_string(file).unwrap());
        for sym in forbidden_in_base {
            assert!(
                !code.contains(sym),
                "{} must not reference runtime symbol {sym}",
                file.display()
            );
        }
    }

    // 4. Direct planners/lowerings and pure shared graph builders must import neutral `crate::graph`
    //    instead of `synapse::graph`, `synapse::ops`, or `synapse::ffi::SynDataType`.
    let direct_targets = [
        "src/engine/inkling2/direct",
        "src/engine/qwen3/direct.rs",
        "src/engine/qwen3/direct",
        "src/engine/qwen4/direct",
        "src/engine/shared/wave_graph.rs",
        "src/engine/shared/gdn_prefill.rs",
        "src/engine/direct_gdn/graph.rs",
        "src/engine/direct_experts.rs",
        "src/engine/direct_fp8.rs",
        "src/engine/sampler.rs",
    ];
    let mut direct_files = Vec::new();
    for rel in direct_targets {
        collect_rs(&manifest_dir.join(rel), &mut direct_files);
    }
    direct_files.sort();
    direct_files.dedup();
    assert!(
        direct_files.len() >= 40,
        "expected Direct planner/lowering files, found {}",
        direct_files.len()
    );
    let forbidden_in_direct = [
        "synapse::graph",
        "synapse::ops",
        "synapse::ffi::SynDataType",
        "synapse::ffi::SynDeviceType",
        "synapse::ffi::SynTensorType",
        "synapse::ffi::SynGraphAttribute",
    ];
    let mut violations = Vec::new();
    for file in &direct_files {
        let code = strip_comments_and_strings(&std::fs::read_to_string(file).unwrap());
        for pat in forbidden_in_direct {
            if code.contains(pat) {
                violations.push(format!("{} references {pat}", file.display()));
            }
        }
        // Also catch grouped imports like `use crate::synapse::{ffi::SynDataType, graph::...}`.
        if code.contains("synapse::{")
            && (code.contains("SynDataType") || code.contains("graph::") || code.contains("ops::"))
        {
            violations.push(format!(
                "{} imports graph/dtype/ops through grouped synapse::{{...}}",
                file.display()
            ));
        }
    }
    assert!(
        violations.is_empty(),
        "Direct / neutral modules must use crate::graph instead of synapse graph/ops/dtype:\n{}",
        violations.join("\n")
    );
}

//! Compile-time and source-level boundary checks for the device-independent neutral graph owner
//! (`gaudium_base::graph`) vs Synapse recipe compilation (`gaudium_card::synapse::graph`).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

#[path = "support/ownership_paths.rs"]
mod ownership_paths;
use ownership_paths::{
    disk_tree, fixture, function_body, has_prefix, neutral_builder, segments, starts, tokens, Tok,
    Tree,
};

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
        let src = std::fs::read_to_string(file).unwrap();
        for (token, line) in tokens(&src) {
            let Tok::Word(word) = token else { continue };
            for sym in forbidden_in_base {
                assert!(
                    !word.contains(sym),
                    "{}:{line} must not reference runtime symbol {sym}",
                    file.display()
                );
            }
        }
    }

    // 4. Direct planners/lowerings and pure shared graph builders must import neutral `crate::graph`
    //    instead of `synapse::graph`, `synapse::ops`, or `synapse::ffi::SynDataType`.
    let direct_targets = [
        "src/engine/gemma4/direct",
        "src/engine/inkling2/direct",
        "src/engine/muse_glimmer/direct",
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
    let tree = disk_tree("src/lib.rs");
    for module in ["engine::shared::wave_graph", "engine::direct_gdn::graph"] {
        assert!(tree.modules.contains(&segments(module)), "missing {module}");
    }
    let files = direct_files
        .iter()
        .map(|file| file.strip_prefix(manifest_dir).unwrap().to_str().unwrap())
        .collect::<BTreeSet<_>>();
    for file in &files {
        assert!(tree.files.contains(*file), "unscanned Direct source {file}");
    }
    let violations = graph_violations(&tree, &files);
    assert!(
        violations.is_empty(),
        "Direct / neutral modules must use crate::graph instead of synapse graph/ops/dtype:\n{}",
        violations.into_iter().collect::<Vec<_>>().join("\n")
    );
}

/// Direct execution can use device services such as uploads, but graph data
/// and operations must come from the neutral owner, even through a facade.
fn graph_violations(tree: &Tree, files: &BTreeSet<&str>) -> BTreeSet<String> {
    let mut bad = BTreeSet::new();
    // Remove these three one-use exceptions when SpecInfo::drafter_matrix
    // and its worker metadata test use the neutral DataType spelling.
    let mut metadata = BTreeSet::from(
        [
            ("engine::muse_glimmer::direct::fusion", "Bf16"),
            ("engine::muse_glimmer::direct::fusion", "Fp8_143"),
            ("engine::muse_glimmer::direct::worker::tests", "Fp8_143"),
        ]
        .map(|(module, variant)| (module.to_owned(), variant.to_owned())),
    );
    for (index, reference) in tree.references.iter().enumerate() {
        let site = &reference.site;
        let direct = matches!(&site.module[..], [root, _, kind, ..]
            if root == "engine" && kind == "direct");
        if !direct && !files.contains(site.file.as_str()) && !neutral_builder(&site.module) {
            continue;
        }
        if reference.import.is_none()
            && reference.path.len() == 5
            && starts(&reference.path, "crate::synapse::ffi::SynDataType")
            && metadata.remove(&(site.module.join("::"), reference.path[4].clone()))
        {
            continue;
        }
        for target in tree.targets(index) {
            let path = if starts(&target, "gaudium_card") {
                &target[1..]
            } else {
                &target
            };
            let glob = reference
                .import
                .as_ref()
                .is_some_and(|(name, _)| name == "*");
            let graph_type = has_prefix(
                path,
                &[
                    "synapse::ffi::SynDataType",
                    "synapse::ffi::SynDeviceType",
                    "synapse::ffi::SynTensorType",
                    "synapse::ffi::SynGraphAttribute",
                ],
            );
            if has_prefix(path, &["synapse::graph", "synapse::ops"])
                || graph_type
                || (glob && (path == ["synapse"] || path == ["synapse", "ffi"]))
            {
                bad.insert(
                    site.diagnostic(&path.join("::"), "use neutral graph data and operations"),
                );
            }
        }
    }
    if !files.is_empty() {
        for (module, variant) in metadata {
            bad.insert(format!(
                "{module}: remove stale SynDataType::{variant} exception"
            ));
        }
    }
    bad
}

#[test]
fn graph_imports_follow_aliases_without_rejecting_neutral_data_or_execution_services() {
    let tree = fixture(
        "src/lib.rs",
        &[(
            "src/lib.rs",
            r#"
        pub use gaudium_base::graph;
        pub use gaudium_card::synapse;
        mod facade {
            pub use crate::synapse::{ops as parameters, ffi as types};
        }
        mod engine {
            mod shared {
                mod wave_graph {
                    use crate::graph::{DataType as SynDataType, GraphBuilder, ops::u32_params};
                    use crate::synapse as backend;
                    use backend::graph::GraphBuilder as DeviceBuilder;
                }
            }
            mod qwen3 {
                mod direct {
                    use crate::synapse::upload::ChunkHeads;
                    use crate::facade::{parameters::u32_params, types::SynDataType as Ty};
                    fn build() { gaudium_card::synapse::graph::GraphBuilder::new(); }
                }
            }
        }
    "#,
        )],
    );
    let bad = graph_violations(&tree, &BTreeSet::new());
    assert_eq!(bad.len(), 4, "{bad:#?}");
    for (module, target) in [
        ("engine::shared::wave_graph", "graph::GraphBuilder"),
        ("engine::qwen3::direct", "ops::u32_params"),
        ("engine::qwen3::direct", "ffi::SynDataType"),
        ("engine::qwen3::direct", "graph::GraphBuilder::new"),
    ] {
        let expected = format!("[{module}] -> synapse::{target}:");
        assert!(bad.iter().any(|edge| edge.contains(&expected)), "{bad:#?}");
    }
}

#[test]
fn direct_graph_checks_follow_external_globs_and_type_aliases() {
    let tree = fixture(
        "src/lib.rs",
        &[(
            "src/lib.rs",
            r#"
        mod facade {
            pub use gaudium_card::synapse::graph::*;
            pub type Builder = gaudium_card::synapse::graph::GraphBuilder;
            pub type Data = gaudium_base::graph::DataType;
        }
        mod engine {
            mod shared { mod wave_graph { use crate::facade::GraphBuilder; } }
            mod gemma4 { mod direct { mod runtime {
                use crate::facade::{Builder, Data};
                use gaudium_card::synapse::graph::GraphBuilder;
            } } }
            mod other { mod direct { use crate::facade::Builder; } }
        }
    "#,
        )],
    );
    let bad = graph_violations(&tree, &BTreeSet::new());
    assert_eq!(bad.len(), 4, "{bad:#?}");
    for (line, module) in [
        (8, "shared::wave_graph"),
        (10, "gemma4::direct::runtime"),
        (11, "gemma4::direct::runtime"),
        (13, "other::direct"),
    ] {
        let expected =
            format!("src/lib.rs:{line} [engine::{module}] -> synapse::graph::GraphBuilder:");
        assert!(bad.iter().any(|e| e.starts_with(&expected)), "{bad:#?}");
    }
}

#[test]
fn direct_ffi_types_are_checked_outside_the_original_planners() {
    let tree = fixture(
        "src/lib.rs",
        &[(
            "src/lib.rs",
            r#"
        pub use gaudium_card::synapse;
        mod engine {
            mod muse_glimmer { mod direct { mod fusion {
                use crate::synapse::ffi::SynDataType as Type;
                fn another() {
                    let _ = crate::synapse::ffi::SynDataType::Float;
                    let _ = crate::synapse::ffi::SynDataType::Bf16;
                    let _ = crate::synapse::ffi::SynDataType::Bf16;
                }
            } } }
            mod other { mod direct {
                use crate::synapse::ffi::SynGraphAttribute;
                use gaudium_base::graph::DataType;
            } }
        }
    "#,
        )],
    );
    let bad = graph_violations(&tree, &BTreeSet::new());
    assert_eq!(bad.len(), 4, "{bad:#?}");
    for name in [
        "SynDataType",
        "SynDataType::Float",
        "SynDataType::Bf16",
        "SynGraphAttribute",
    ] {
        let edge = format!(" -> synapse::ffi::{name}: ");
        assert!(bad.iter().any(|e| e.contains(&edge)), "{bad:#?}");
    }
}

#[test]
fn shared_sources_outside_the_crate_are_scanned_through_their_path_overrides() {
    let tree = fixture(
        "src/lib.rs",
        &[
            ("src/lib.rs", "mod gguf;"),
            (
                "src/gguf/mod.rs",
                r#"#[path = "../../../third_party/./grids/unused/../tables.rs"] mod grids;"#,
            ),
            (
                "../third_party/grids/tables.rs",
                "use gaudium_card::synapse::graph::GraphBuilder;",
            ),
        ],
    );
    assert!(tree.files.contains("../third_party/grids/tables.rs"));
    let found = |reference: usize| {
        tree.targets(reference)
            .contains(&segments("gaudium_card::synapse::graph::GraphBuilder"))
    };
    assert!((0..tree.references.len()).any(found));
}

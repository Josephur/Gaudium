//! Dependency checks over the checked-in Rust and OpenRattle module trees.
use std::collections::{BTreeMap, BTreeSet};

#[path = "../../../tests/support/ownership_paths.rs"]
mod ownership_paths;
use ownership_paths::{disk_tree, fixture, has_prefix, neutral_builder, segments, starts, Tree};

const FAMILIES: &[&str] = &[
    "qwen3",
    "qwen4",
    "qwen_image",
    "gemma4",
    "muse_glimmer",
    "inkling2",
    "nemochonk",
];

fn family(path: &[String]) -> Option<&'static str> {
    if !starts(path, "engine") {
        return None;
    }
    let top = path.get(1)?;
    FAMILIES
        .iter()
        .copied()
        .find(|f| top == f || top.strip_prefix(f).is_some_and(|s| s.starts_with('_')))
}

fn device(path: &[String]) -> bool {
    has_prefix(path, &[
        "gaudium_card", "g2cf_exec::runtime", "g2cf_exec::scal", "g2cf_exec::pdma",
        "g2cf_exec::dmabuf", "g2cf_exec::dec", "g2cf_exec::firmware",
        "engine::direct_owner", "engine::direct_load", "engine::direct_worker",
        "engine::direct_batch_worker", "engine::qwen_image::direct", "engine::qwen_image::direct_flow",
    ]) || (family(path).is_some() && path.iter().skip(2).any(|s| s == "device"))
        // A whole SDK import or glob makes its live API available under a new name.
        || path == ["g2cf_exec"]
}

fn planning(path: &[String]) -> bool {
    neutral_builder(path)
        || has_prefix(
            path,
            &[
                "engine::direct_graph",
                "engine::direct_abi",
                "engine::direct_windows",
                "engine::direct_order",
                "engine::direct_prompt",
                "engine::direct_schedule",
                "engine::direct_plans",
                "engine::direct_vit::plan",
                "engine::qwen4::direct::planner",
                "engine::gemma4::direct::plan",
                "engine::inkling2::direct::plan",
                "engine::nemochonk::experts::direct_kernels::contracts",
                "engine::nemochonk::experts::direct_kernels::contracts_v2",
                "engine::nemochonk::experts::direct_kernels::contracts_wave",
                "engine::qwen_image::config",
                "engine::qwen_image::weights",
                "model_spec",
            ],
        )
}

type Legacy = (
    &'static str,
    &'static str,
    &'static [&'static str],
    &'static str,
);

/// These exact interfaces still cross a boundary today. A removed edge must remove its entry.
#[rustfmt::skip]
const LEGACY: &[Legacy] = &[
    ("src/engine/direct_graph.rs", "engine::direct_graph", &["g2cf_exec::runtime::dag::DagBinder", "g2cf_exec::runtime::dag::DagSession", "g2cf_exec::runtime::dag::PreparedDag"], "move graph binding and preparation to the executor"),
    ("src/engine/direct_abi.rs", "engine::direct_abi", &["g2cf_exec::runtime::dag::DagBinder", "g2cf_exec::runtime::dag::DagSession", "g2cf_exec::runtime::dag::StagedKernel"], "move kernel staging out of ABI validation"),
    ("src/engine/direct_windows.rs", "engine::direct_windows", &["g2cf_exec::runtime::dag::DagSession", "g2cf_exec::runtime::dag::StagedKernel"], "move resident kernel staging to the executor"),
    ("src/engine/inkling2/direct/plan.rs", "engine::inkling2::direct::plan", &["engine::direct_owner", "engine::direct_owner::wide_commands"], "pass the command area into the planner"),
    ("src/model_spec/mod.rs", "model_spec", &["engine::fp8_graph::split_layer_name"], "move layer name parsing below the engine"),
    ("src/model_spec/mod.rs", "model_spec", &[
        "engine::rope::RopeFacts", "engine::rope::card_extension", "engine::rope::Rope",
        "engine::rope::Rope::native", "engine::rope::Rope::yarn",
    ], "move rotary position facts and construction below the engine"),
    ("src/model_spec/helpers.rs", "model_spec::helpers", &["engine::rope::Yarn", "engine::rope::Yarn::new"], "share a host Yarn description"),
    ("src/model_spec/families.rs", "model_spec::families", &["engine::lm_head::LmHeadPrecision::Bf16"], "share the readout precision type"),
    ("src/model_spec/parse.rs", "model_spec::parse", &[
        "engine::lm_head::LmHeadPrecision::Bf16", "engine::moe_autoround::AutoRoundConfig::from_config_root",
    ], "share readout and quantization configuration below the engine"),
    ("src/model_spec/types.rs", "model_spec::types", &[
        "engine::lm_head::LmHeadPrecision", "engine::moe_autoround::ArPlan",
        "engine::moe_autoround::AutoRoundConfig", "engine::rope::Yarn",
    ], "share readout, quantization and rotary descriptions below the engine"),
    ("src/model_spec_rattle.rs", "model_spec::rattle", &[
        "engine::lm_head::LmHeadPrecision::Bf16", "engine::moe_autoround::AutoRoundConfig::from_config_root",
        "engine::rope::Yarn", "engine::rope::Yarn::new",
    ], "convert the bridge result to host configuration types"),
    ("src/model_spec/tests.rs", "model_spec::tests", &[
        "engine::model_spec", "engine::moe::supported_shape", "engine::moe::wide_inter",
    ], "move engine integration assertions into engine tests"),
    ("src/server/outparse/scan.rs", "server::outparse::scan", &[
        "gaudium_rattle::server_text::outparse::Words", "gaudium_rattle::server_text::outparse::Words::new",
    ], "encapsulate Words in the outparse bridge"),
];

// Retire this table when the checkpoint specification moves out of the engine (#868).
// Both the public cache formats and their definitions in state are resolved targets.
#[rustfmt::skip]
const ENGINE_SPEC: &[Legacy] = &[
    ("src/model_spec/families.rs", "model_spec::families", &[
        "engine::nemochonk::spec::NemoChonkSpec", "engine::nemochonk::spec::NemoChonkSpec::from_params_json",
        "engine::nemochonk::spec::IndexerCacheFormat::Bf16", "engine::nemochonk::spec::IndexerCacheFormat::Fp8Group128",
        "engine::nemochonk::spec::KvCacheFormat::Bf16", "engine::nemochonk::spec::KvCacheFormat::Fp8Group128F32Scale",
        "engine::nemochonk::spec::KvCacheFormat::Fp8Group128Ue8m0",
        "engine::nemochonk::spec::state::IndexerCacheFormat::Bf16", "engine::nemochonk::spec::state::IndexerCacheFormat::Fp8Group128",
        "engine::nemochonk::spec::state::KvCacheFormat::Bf16", "engine::nemochonk::spec::state::KvCacheFormat::Fp8Group128F32Scale",
        "engine::nemochonk::spec::state::KvCacheFormat::Fp8Group128Ue8m0",
    ], "read cache formats from the host specification"),
    ("src/model_spec/types.rs", "model_spec::types", &["engine::nemochonk::spec::NemoChonkSpec"], "store the host specification"),
    ("src/model_spec/tests.rs", "model_spec::tests", &["engine::nemochonk::spec::tests::NANO_PARAMS"], "use the host specification fixture"),
];

fn engine_rule(from: &[String], to: &[String]) -> Option<&'static str> {
    if starts(to, "gaudium_rattle") {
        let topic = match from.join("::").as_str() {
            "gguf::rattle" => "gaudium_rattle::gguf",
            "model_text::rattle_chat" => "gaudium_rattle::model_text",
            "model_spec::rattle" => "gaudium_rattle::model_spec",
            "engine::nemochonk::spec::rattle" | "model_spec::nemochonk::rattle" => {
                "gaudium_rattle::nemochonk_spec"
            }
            "engine::direct_lanes::retention::rattle" => "gaudium_rattle::retention",
            "engine::direct_prefix::rattle" => "gaudium_rattle::direct_prefix",
            "engine::shared::spec::budget::rattle" => "gaudium_rattle::safety::draft_budget",
            "engine::shared::spec::length::rattle" => "gaudium_rattle::safety::draft_tokens",
            "server::jinja::rattle" => "gaudium_rattle::server_text::jinja",
            "server::outparse::rattle" => "gaudium_rattle::server_text::outparse",
            _ => return Some("raw OpenRattle dependency outside its host bridge"),
        };
        if !starts(to, topic) {
            return Some("OpenRattle bridge depends on a different topic");
        }
    }
    if starts(from, "model_spec") && starts(to, "engine") {
        return Some("checkpoint specification depends on the engine");
    }
    let source = family(from);
    let target = family(to);
    let shared = starts(from, "engine::shared");
    let planner = planning(from);
    if target.is_some()
        && source != target
        && (source.is_some() || shared || planner || starts(to, "engine::qwen4::direct::device"))
    {
        return Some("sibling family dependency");
    }
    if ((source.is_some() || shared) && starts(to, "engine::direct_worker"))
        || ((source == Some("qwen_image") || shared) && starts(to, "engine::direct_batch_worker"))
    {
        return Some("multi-family worker dependency");
    }
    if planner {
        let direct_worker = target.is_some()
            && matches!(to.get(2..4), Some([direct, worker])
                if direct == "direct" && matches!(worker.as_str(), "worker" | "batch_worker"));
        // These entry points are dispatched outside of the families' Direct worker modules.
        let worker_entry = has_prefix(
            to,
            &[
                "engine::serve_direct_worker",
                "engine::nemochonk::cards::direct_stage::live_worker::serve_live_card_worker",
                "engine::nemochonk::cards::direct_stage::ref_check::serve_ref_worker",
                "engine::nemochonk::cards::stage_loader::live::serve_load_worker",
                "engine::multi_card::live_bench::serve_transport_worker",
                "engine::multi_card::worker::serve::serve_card_worker",
                "engine::multi_card::worker::serve::serve_card_worker_with",
            ],
        );
        if direct_worker || worker_entry {
            return Some("worker dependency in planning or contracts");
        }
        if device(to) {
            return Some("device dependency in planning or contracts");
        }
    }
    if starts(from, "server::images") {
        if target.is_some_and(|f| f != "qwen_image") {
            return Some("image HTTP adapter dependency on a text family");
        }
        // These job and lifecycle types are intentionally exported by qwen_image.
        let image_api = has_prefix(
            to,
            &[
                "engine::qwen_image::direct::ImageJob",
                "engine::qwen_image::direct::lanes::ImageJob",
                "engine::qwen_image::direct::Prepared",
                "engine::qwen_image::direct::ResidentSession",
                "engine::qwen_image::direct::host",
                "engine::qwen_image::direct::lanes::host",
                "gaudium_card::live_report",
                "gaudium_card::live_profile",
            ],
        );
        if device(to) && !image_api {
            return Some("device dependency in the image HTTP adapter");
        }
    }
    None
}

fn engine_violations(tree: &Tree, require_legacy: bool) -> BTreeSet<String> {
    let mut bad = BTreeSet::new();
    // Never allow the old paths through the engine compatibility re-export.
    let old_spec = tree.modules.contains(&segments("engine::nemochonk::spec"))
        && !tree.modules.contains(&segments("model_spec::nemochonk"));
    let legacy = LEGACY.iter().chain(ENGINE_SPEC.iter().filter(|_| old_spec));
    let mut legacy_seen = BTreeSet::new();
    let mut worker_name = false;
    for (index, r) in tree.references.iter().enumerate() {
        let from = &r.site.module;
        let owner = family(from);
        let wildcard_export = r
            .import
            .as_ref()
            .is_some_and(|(name, public)| *public && name == "*");
        for target in tree.targets(index) {
            if wildcard_export
                && (target == ["engine"]
                    || family(&target).is_some_and(|family| owner != Some(family)))
            {
                bad.insert(r.site.diagnostic(
                    &target.join("::"),
                    "wildcard re-export crosses model ownership",
                ));
                continue;
            }
            let Some(rule) = engine_rule(from, &target) else {
                continue;
            };
            let name = target.join("::");
            if legacy.clone().any(|(file, module, allowed, _)| {
                r.site.file == *file
                    && from.join("::") == *module
                    && allowed.contains(&name.as_str())
                    && r.import.as_ref().is_none_or(|(alias, _)| alias != "*")
            }) {
                legacy_seen.insert((r.site.file.as_str(), name));
            } else if r.site.file == "src/engine/qwen4/direct/mod.rs"
                && from == &segments("engine::qwen4::direct")
                && r.path == segments("crate::engine::direct_worker")
                && name == "engine::direct_worker"
                && r.import
                    .as_ref()
                    .is_some_and(|(alias, public)| *public && alias == "worker")
            {
                // Remove when callers start the worker through engine::direct_worker.
                worker_name = true;
            } else {
                bad.insert(r.site.diagnostic(&name, rule));
            }
        }
    }
    for (site, _, file, _) in &tree.overrides {
        if let Some(rest) = file.strip_prefix("src/engine/") {
            let physical = segments(&format!(
                "engine::{}",
                rest.trim_end_matches(".rs").replace('/', "::")
            ));
            if let Some(rule) = engine_rule(&site.module, &physical) {
                bad.insert(site.diagnostic(file, rule));
            }
        }
    }
    if require_legacy {
        for &(file, _, paths, removal) in legacy {
            for &path in paths {
                if !legacy_seen.contains(&(file, path.to_owned())) {
                    bad.insert(format!(
                        "{file} -> {path}: remove stale exception ({removal})"
                    ));
                }
            }
        }
        if !worker_name {
            bad.insert("remove the stale Qwen 4 worker re-export exception".to_owned());
        }
    }
    bad
}

fn rattle_import_violations(tree: &Tree, root: &str) -> BTreeSet<String> {
    let mut bad = BTreeSet::new();
    for (index, r) in tree.references.iter().enumerate() {
        for target in tree.targets(index) {
            let Some(to) = target.first().map(String::as_str) else {
                continue;
            };
            let from = r.site.module.first().map(String::as_str);
            let rule = if matches!(to, "gaudium" | "g2cf_exec" | "g2cf_proto" | "g2cf_mme_desc")
                || to.starts_with("gaudium_")
            {
                "OpenRattle and its Rust bindings must stay below the host and device crates"
            } else if from.is_some_and(|from| from != to) && tree.modules.contains(&target[..1]) {
                if matches!(from, Some("model_spec" | "model_text" | "nemochonk_spec"))
                    && starts(&target, "files::json")
                {
                    continue;
                }
                "OpenRattle topics can depend on their own modules and the shared JSON parser"
            } else {
                continue;
            };
            bad.insert(r.site.diagnostic(&target.join("::"), rule));
        }
    }
    for (site, _, file, _) in &tree.overrides {
        let Some(relative) = file.strip_prefix(root) else {
            bad.insert(site.diagnostic(file, "OpenRattle path override leaves its source tree"));
            continue;
        };
        let top = relative.split(['/', '.']).next().unwrap();
        if site.module.first().is_some_and(|from| from != top)
            && tree.modules.contains(&[top.to_owned()][..])
        {
            bad.insert(site.diagnostic(file, "OpenRattle path override enters another topic"));
        }
    }
    bad
}

fn binding_violations(host: &Tree, rattle: &Tree) -> BTreeSet<String> {
    let mut bad = BTreeSet::new();
    let mut exports = BTreeMap::new();
    for (site, name) in &rattle.exports {
        if exports.insert(name, site).is_some() {
            bad.insert(site.diagnostic(name, "duplicate OpenRattle export"));
        }
    }
    let mut bound = BTreeSet::new();
    for (site, name) in &host.bindings {
        let Some(export) = exports.get(name) else {
            bad.insert(site.diagnostic(name, "C binding has no OpenRattle export"));
            continue;
        };
        if !bound.insert(name) {
            bad.insert(site.diagnostic(name, "duplicate Rust binding for OpenRattle export"));
        }
        // The optional trial shim is exposed at the Rust root. Drop the mapping if the
        // Rust wrapper moves into a trial module or the shim is removed.
        let trial =
            name == "gr_trial_panic" && site.module.is_empty() && export.module == ["trial"];
        if !trial && site.module.first() != export.module.first() {
            bad.insert(site.diagnostic(
                name,
                &format!(
                    "C binding belongs to {} [{}]",
                    export.file,
                    export.module.join("::")
                ),
            ));
        }
    }
    for (name, site) in exports {
        if !bound.contains(name) {
            bad.insert(site.diagnostic(name, "OpenRattle export has no Rust binding"));
        }
    }
    bad
}

#[test]
fn no_sibling_model_family_imports() {
    let tree = disk_tree("src/lib.rs");
    for family in FAMILIES {
        let name = segments(&format!("engine::{family}"));
        assert!(tree.modules.contains(&name), "missing family {family}");
    }
    for module in [
        "engine::direct_prompt",
        "engine::direct_gdn::graph",
        "engine::shared::wave_graph",
        "model_spec",
        "model_spec::parse",
    ] {
        assert!(tree.modules.contains(&segments(module)), "missing {module}");
    }
    assert!(tree.modules.contains(&segments("server::images::lanes")));
    assert!(tree
        .modules
        .contains(&segments("engine::qwen_image::direct::lanes")));
    let bad = engine_violations(&tree, true);
    assert!(
        bad.is_empty(),
        "architecture violations:\n{}",
        bad.into_iter().collect::<Vec<_>>().join("\n")
    );
}

#[test]
fn openrattle_imports_and_bindings_follow_module_ownership() {
    let host = disk_tree("rattle/src/lib.rs");
    let rattle = disk_tree("rattle/rt/src/lib.rt");
    for owner in [
        "bounds",
        "direct_prefix",
        "files",
        "gguf",
        "grammar",
        "media",
        "model_spec",
        "model_text",
        "nemochonk_spec",
        "safety",
        "server_text",
        "tokenizer",
        "video",
    ] {
        let owner = segments(owner);
        assert!(
            host.modules.contains(&owner) && rattle.modules.contains(&owner),
            "missing OpenRattle owner {owner:?}"
        );
    }
    let mut bad = rattle_import_violations(&host, "rattle/src/");
    bad.extend(rattle_import_violations(&rattle, "rattle/rt/src/"));
    bad.extend(binding_violations(&host, &rattle));
    assert!(
        bad.is_empty(),
        "architecture violations:\n{}",
        bad.into_iter().collect::<Vec<_>>().join("\n")
    );
}

#[test]
fn family_and_planning_checks_follow_aliases_and_path_overrides() {
    let tree = fixture(
        "src/lib.rs",
        &[
            (
                "src/lib.rs",
                r#"
            pub mod engine;
            #[path = "engine/qwen3/detail.rs"]
            mod bridge;
            pub mod registry {
                pub use crate::engine::{qwen3 as Text, qwen_image as Picture};
                pub use g2cf_exec::runtime::dag as Binder;
            }
            pub mod server {
                mod images {
                    use crate::engine::qwen_image::ResidentSession;
                    use crate::registry::Binder::DagSession;
                }
            }
        "#,
            ),
            (
                "src/engine.rs",
                r##"
            pub mod qwen3 { use crate::registry::Picture::ResidentSession; }
            pub mod qwen4 {
                pub mod direct {
                    pub mod device { pub use crate::engine::shared::lease::Lease; }
                }
            }
            pub mod shared {
                pub use crate::registry::Picture as Hidden;
                pub mod lease { pub struct Lease; }
            }
            mod direct_owner {
                use super::qwen4::direct::device as legacy;
                use super::shared::lease::Lease;
                fn hold(_: legacy::Lease, _: Lease) {}
            }
            pub mod direct_plans {
                fn with_alias() {
                    use crate::registry as facade;
                    let _ = facade::Binder::DagSession::prepare();
                }
                use g2cf_exec::{arena::Span, packets::dag::Node};
                // use g2cf_exec::runtime::dag::DagSession;
                const EXAMPLE: &str = r#"g2cf_exec::scal::Device"#;
            }
            pub mod qwen_image;
        "##,
            ),
            (
                "src/engine/qwen_image/mod.rs",
                r#"
            #[path = "neutral.rs"]
            mod helpers;
            #[path = "../qwen3/detail.rs"]
            mod hidden;
            pub(crate) use direct::ResidentSession;
            mod direct { pub struct ResidentSession; }
        "#,
            ),
            (
                "src/engine/qwen_image/neutral.rs",
                r#"
            use crate::{self as root};
            pub use root::registry::{Text::{self as decoder},};
            use root::bridge::Bypass;
            use super::direct::ResidentSession;
        "#,
            ),
            ("src/engine/qwen3/detail.rs", ""),
        ],
    );
    let bad = engine_violations(&tree, false);
    for (at, path) in [
        ("engine::qwen3", "engine::qwen_image::ResidentSession"),
        ("engine::shared", "engine::qwen_image"),
        ("engine::direct_owner", "engine::qwen4::direct::device::Lease"),
        ("engine::qwen_image::helpers", "engine::qwen3"),
        (
            "engine::qwen_image::helpers",
            "engine::qwen3::detail::Bypass",
        ),
        ("engine::qwen_image", "src/engine/qwen3/detail.rs"),
        (
            "engine::direct_plans",
            "g2cf_exec::runtime::dag::DagSession::prepare",
        ),
        ("server::images", "g2cf_exec::runtime::dag::DagSession"),
    ] {
        let expected = format!("[{at}] -> {path}:");
        assert!(
            bad.iter().any(|e| e.contains(&expected)),
            "missing {expected} in {bad:#?}"
        );
    }
    assert!(
        bad.iter().all(|e| ![
            "::Span",
            "::Node",
            "::scal",
            "engine::direct_owner] -> engine::shared::lease",
            "server::images] -> engine::qwen_image"
        ]
        .iter()
        .any(|ok| e.contains(ok))),
        "{bad:#?}"
    );
}

#[test]
fn prompt_and_graph_planners_accept_data_but_reject_family_and_device_aliases() {
    for module in [
        "direct_prompt",
        "direct_order",
        "direct_gdn::graph",
        "shared::wave_graph",
        "direct_experts",
        "direct_fp8",
        "sampler",
    ] {
        let body = r#"
            use crate::graph::{GraphBuilder, DataType as SynDataType, ops::u32_params};
            use crate::model_spec::{ModelSpec, nemochonk::NemoChonkSpec};
            use g2cf_exec::{arena::Span, packets::dag::Node};
            use crate::engine::qwen4::direct::MAX_ROWS as MAX;
            use crate::backend::dag::DagSession as Session;
        "#;
        let nested = module.rsplit("::").fold(body.to_owned(), |src, name| {
            format!("mod {name} {{ {src} }}")
        });
        let src = format!(
            r#"
            pub use gaudium_base::graph;
            pub use g2cf_exec::runtime as backend;
            mod engine {{ {nested} }}
        "#
        );
        let tree = fixture("src/lib.rs", &[("src/lib.rs", &src)]);
        let bad = engine_violations(&tree, false);
        assert_eq!(bad.len(), 2, "{module}: {bad:#?}");
        for expected in [
            "engine::qwen4::direct::MAX_ROWS: sibling family dependency",
            "g2cf_exec::runtime::dag::DagSession: device dependency in planning or contracts",
        ] {
            let edge = format!("[engine::{module}] -> {expected}");
            assert!(bad.iter().any(|e| e.ends_with(&edge)), "{bad:#?}");
        }
    }
}

#[test]
fn model_spec_root_and_children_only_keep_named_engine_edges() {
    let tree = fixture(
        "src/lib.rs",
        &[
            ("src/lib.rs", "mod model_spec;"),
            (
                "src/model_spec/mod.rs",
                r#"
            use crate::engine::rope::{Rope, Yarn};
            use g2cf_exec::runtime::dag::DagSession;
            mod parse;
        "#,
            ),
            (
                "src/model_spec/parse.rs",
                r#"
            use crate::engine::lm_head::LmHeadPrecision::{Bf16, Fp8};
            use crate::engine::nemochonk::spec::NemoChonkSpec;
            use gaudium_card::synapse as backend;
        "#,
            ),
        ],
    );
    let bad = engine_violations(&tree, false);
    assert_eq!(bad.len(), 5, "{bad:#?}");
    for expected in [
        "[model_spec] -> engine::rope::Yarn: checkpoint specification depends on the engine",
        "[model_spec] -> g2cf_exec::runtime::dag::DagSession: device dependency in planning or contracts",
        "[model_spec::parse] -> engine::lm_head::LmHeadPrecision::Fp8: checkpoint specification depends on the engine",
        "[model_spec::parse] -> engine::nemochonk::spec::NemoChonkSpec: checkpoint specification depends on the engine",
        "[model_spec::parse] -> gaudium_card::synapse: device dependency in planning or contracts",
    ] {
        assert!(bad.iter().any(|e| e.ends_with(expected)), "{bad:#?}");
    }
}

#[test]
fn engine_spec_exceptions_expire_with_the_move_to_model_spec() {
    for (owner, spec, expected) in [
        ("pub mod spec {}", "", 0),
        (
            "pub use crate::model_spec::nemochonk as spec;",
            "pub mod nemochonk {}",
            1,
        ),
    ] {
        let root = format!("mod engine {{ mod nemochonk {{ {owner} }} }} mod model_spec;");
        let model = format!("mod types; {spec}");
        let tree = fixture(
            "src/lib.rs",
            &[
                ("src/lib.rs", &root),
                ("src/model_spec/mod.rs", &model),
                (
                    "src/model_spec/types.rs",
                    "use crate::engine::nemochonk::spec::NemoChonkSpec;",
                ),
            ],
        );
        let bad = engine_violations(&tree, false);
        assert_eq!(bad.len(), expected, "{bad:#?}");
    }
}

#[test]
fn host_imports_openrattle_only_through_the_matching_bridge() {
    let tree = fixture(
        "src/lib.rs",
        &[(
            "src/lib.rs",
            r#"
        mod model_spec {
            mod rattle {
                use gaudium_rattle::model_spec as rt;
                use gaudium_rattle::media;
                fn parse(_: rt::Spec) {}
            }
        }
        mod gguf {
            mod rattle {
                pub use gaudium_rattle::gguf as raw;
                pub use gaudium_rattle::gguf::*;
            }
        }
        mod engine {
            mod direct_prompt {
                use gaudium_rattle::media;
                use crate::gguf::rattle::raw::Room;
                use crate::gguf::rattle::Span;
            }
        }
        mod other { use ::gaudium_rattle::model_spec; }
    "#,
        )],
    );
    let bad = engine_violations(&tree, false);
    assert_eq!(bad.len(), 5, "{bad:#?}");
    for expected in [
        "[model_spec::rattle] -> gaudium_rattle::media: OpenRattle bridge depends on a different topic",
        "[engine::direct_prompt] -> gaudium_rattle::media: raw OpenRattle dependency outside its host bridge",
        "[engine::direct_prompt] -> gaudium_rattle::gguf::Room: raw OpenRattle dependency outside its host bridge",
        "[engine::direct_prompt] -> gaudium_rattle::gguf::Span: raw OpenRattle dependency outside its host bridge",
        "[other] -> gaudium_rattle::model_spec: raw OpenRattle dependency outside its host bridge",
    ] {
        assert!(bad.iter().any(|e| e.ends_with(expected)), "{bad:#?}");
    }
}

#[test]
fn direct_prefix_reaches_openrattle_only_through_its_own_bridge() {
    let tree = fixture(
        "src/lib.rs",
        &[(
            "src/lib.rs",
            r#"
        mod engine {
            mod direct_prefix {
                mod rattle {
                    use gaudium_rattle::direct_prefix as rt;
                    use gaudium_rattle::model_spec::Spec;
                    pub use gaudium_rattle::direct_prefix::PlanError as Raw;
                    pub fn plan(_: rt::Region) { rt::plan(); }
                }
                use rattle::plan;
                use rattle::Raw;
                use gaudium_rattle::direct_prefix::Region;
            }
            mod direct_lanes {
                mod staging {
                    use gaudium_rattle::direct_prefix::plan;
                }
            }
            mod gemma4 { use gaudium_rattle::direct_prefix::plan; }
        }
    "#,
        )],
    );
    let bad = engine_violations(&tree, false);
    let raw = "raw OpenRattle dependency outside its host bridge";
    let expected = [
        "[engine::direct_prefix::rattle] -> gaudium_rattle::model_spec::Spec: OpenRattle bridge depends on a different topic".to_string(),
        format!("[engine::direct_prefix] -> gaudium_rattle::direct_prefix::PlanError: {raw}"),
        format!("[engine::direct_prefix] -> gaudium_rattle::direct_prefix::Region: {raw}"),
        format!("[engine::direct_lanes::staging] -> gaudium_rattle::direct_prefix::plan: {raw}"),
        format!("[engine::gemma4] -> gaudium_rattle::direct_prefix::plan: {raw}"),
    ];
    assert_eq!(bad.len(), expected.len(), "{bad:#?}");
    for expected in &expected {
        assert!(bad.iter().any(|e| e.ends_with(expected.as_str())), "{expected}: {bad:#?}");
    }
}

#[test]
fn draft_tokens_reach_openrattle_only_through_their_own_bridge() {
    let tree = fixture(
        "src/lib.rs",
        &[(
            "src/lib.rs",
            r#"
        mod engine {
            mod shared {
                mod spec {
                    mod length {
                        mod rattle {
                            use gaudium_rattle::safety::draft_tokens as rt;
                            use gaudium_rattle::safety::lanes;
                            use gaudium_rattle::safety as every;
                            pub fn wish(_: rt::Wish) { rt::widths(); }
                        }
                        use rattle::wish;
                        use gaudium_rattle::safety::draft_tokens::Wish;
                    }
                    mod budget {
                        mod rattle {
                            use gaudium_rattle::safety::draft_budget::look;
                            use gaudium_rattle::safety::draft_tokens::most;
                        }
                        use gaudium_rattle::safety::draft_budget::pays;
                    }
                    mod width {
                        mod rattle { use gaudium_rattle::safety::draft_tokens::cover; }
                    }
                }
            }
            mod direct_lanes { use gaudium_rattle::safety::draft_tokens::kept; }
            mod gemma4 { use gaudium_rattle::safety::draft_tokens::widths; }
        }
    "#,
        )],
    );
    let bad = engine_violations(&tree, false);
    let (raw, topic) = ("raw OpenRattle dependency outside its host bridge", "OpenRattle bridge depends on a different topic");
    let expected = [
        format!("[engine::shared::spec::length::rattle] -> gaudium_rattle::safety::lanes: {topic}"),
        format!("[engine::shared::spec::length::rattle] -> gaudium_rattle::safety: {topic}"),
        format!("[engine::shared::spec::length] -> gaudium_rattle::safety::draft_tokens::Wish: {raw}"),
        format!("[engine::shared::spec::budget::rattle] -> gaudium_rattle::safety::draft_tokens::most: {topic}"),
        format!("[engine::shared::spec::budget] -> gaudium_rattle::safety::draft_budget::pays: {raw}"),
        format!("[engine::shared::spec::width::rattle] -> gaudium_rattle::safety::draft_tokens::cover: {raw}"),
        format!("[engine::direct_lanes] -> gaudium_rattle::safety::draft_tokens::kept: {raw}"),
        format!("[engine::gemma4] -> gaudium_rattle::safety::draft_tokens::widths: {raw}"),
    ];
    assert_eq!(bad.len(), expected.len(), "{bad:#?}");
    for expected in &expected {
        assert!(bad.iter().any(|e| e.ends_with(expected)), "missing {expected} in {bad:#?}");
    }
}

#[test]
fn lane_retention_reaches_openrattle_only_through_its_own_bridge() {
    let tree = fixture(
        "src/lib.rs",
        &[(
            "src/lib.rs",
            r#"
        mod engine {
            mod direct_lanes {
                use gaudium_rattle::retention::plan;
                mod retention {
                    mod rattle {
                        use gaudium_rattle::retention as rt;
                        use gaudium_rattle::model_spec::Spec;
                        pub use gaudium_rattle::retention::Refused as Raw;
                        pub fn sized(_: rt::Sized) { rt::plan(); }
                    }
                    use rattle::sized;
                    use rattle::Raw;
                    use gaudium_rattle::retention::Sized;
                }
                mod staging {
                    mod rattle { use gaudium_rattle::retention::plan; }
                }
            }
            mod gemma4 { use gaudium_rattle::retention::plan; }
        }
    "#,
        )],
    );
    let bad = engine_violations(&tree, false);
    let raw = "raw OpenRattle dependency outside its host bridge";
    let expected = [
        "[engine::direct_lanes::retention::rattle] -> gaudium_rattle::model_spec::Spec: OpenRattle bridge depends on a different topic".to_string(),
        format!("[engine::direct_lanes] -> gaudium_rattle::retention::plan: {raw}"),
        format!("[engine::direct_lanes::retention] -> gaudium_rattle::retention::Refused: {raw}"),
        format!("[engine::direct_lanes::retention] -> gaudium_rattle::retention::Sized: {raw}"),
        format!("[engine::direct_lanes::staging::rattle] -> gaudium_rattle::retention::plan: {raw}"),
        format!("[engine::gemma4] -> gaudium_rattle::retention::plan: {raw}"),
    ];
    // the bridge's own topic and the parent's use of its converted answer are not among them
    assert_eq!(bad.len(), expected.len(), "{bad:#?}");
    for expected in &expected {
        assert!(bad.iter().any(|e| e.ends_with(expected.as_str())), "{expected}: {bad:#?}");
    }
}

#[test]
fn checkpoint_spec_can_be_reexported_by_the_engine_but_cannot_depend_on_it() {
    let tree = fixture(
        "src/lib.rs",
        &[(
            "src/lib.rs",
            r#"
        mod model_spec {
            pub mod nemochonk {
                use crate::json::JsonValue;
                mod rattle { use gaudium_rattle::nemochonk_spec as rt; }
                pub struct NemoChonkSpec;
                mod invalid {
                    use crate::engine::nemochonk::cards as live;
                    use g2cf_exec::runtime::dag::DagSession;
                }
            }
        }
        mod engine {
            mod nemochonk { pub use crate::model_spec::nemochonk as spec; }
            mod direct_prompt { use crate::model_spec::nemochonk::NemoChonkSpec; }
            mod qwen4 { use crate::engine::nemochonk::spec::NemoChonkSpec; }
        }
    "#,
        )],
    );
    let bad = engine_violations(&tree, false);
    assert_eq!(bad.len(), 3, "{bad:#?}");
    for expected in [
        "[model_spec::nemochonk::invalid] -> engine::nemochonk::cards: checkpoint specification depends on the engine",
        "[model_spec::nemochonk::invalid] -> g2cf_exec::runtime::dag::DagSession: device dependency in planning or contracts",
        "[engine::qwen4] -> engine::nemochonk::spec::NemoChonkSpec: sibling family dependency",
    ] {
        assert!(bad.iter().any(|e| e.ends_with(expected)), "{bad:#?}");
    }
}

#[test]
fn planners_cannot_import_worker_entry_points() {
    let tree = fixture(
        "src/lib.rs",
        &[(
            "src/lib.rs",
            r#"
            mod engine {
                mod gemma4 {
                    mod direct {
                        pub use worker::serve_worker;
                        mod worker { pub fn serve_worker() {} }
                        struct Layout;
                        mod plan {
                            use super::{serve_worker as dispatch, Layout};
                        }
                        mod runtime {
                            use super::serve_worker;
                        }
                    }
                }
                mod qwen4 {
                    mod direct {
                        mod batch_worker { pub fn serve_worker() {} }
                        mod planner {
                            use super::batch_worker::serve_worker;
                        }
                    }
                }
                mod nemochonk {
                    mod cards {
                        pub mod direct_stage {
                            pub use live_worker::serve_live_card_worker;
                            mod live_worker { pub fn serve_live_card_worker() {} }
                            pub struct BorderBanksLayout;
                        }
                    }
                    mod experts {
                        mod direct_kernels {
                            mod contracts {
                                use super::super::super::cards::direct_stage::{
                                    serve_live_card_worker, BorderBanksLayout,
                                };
                            }
                        }
                    }
                }
            }
            "#,
        )],
    );
    let bad = engine_violations(&tree, false);
    assert_eq!(bad.len(), 3, "{bad:#?}");
    for expected in [
        "[engine::gemma4::direct::plan] -> engine::gemma4::direct::worker::serve_worker",
        "[engine::qwen4::direct::planner] -> engine::qwen4::direct::batch_worker::serve_worker",
        concat!(
            "[engine::nemochonk::experts::direct_kernels::contracts] -> ",
            "engine::nemochonk::cards::direct_stage::live_worker::serve_live_card_worker"
        ),
    ] {
        let expected = format!("{expected}: worker dependency in planning or contracts");
        assert!(bad.iter().any(|edge| edge.ends_with(&expected)), "{bad:#?}");
    }
}

#[test]
fn conditional_module_paths_include_default_and_alternate_sources() {
    let tree = fixture(
        "src/lib.rs",
        &[
            ("src/lib.rs", "mod engine;"),
            (
                "src/engine.rs",
                r#"
                #[cfg_attr(all(feature = "demo", unix), allow(dead_code), path = "engine/demo.rs")]
                mod direct_plans;
                #[cfg(all(feature = "demo", unix))]
                #[cfg_attr(feature = "demo", cfg_attr(unix, path = "engine/graph_demo.rs"))]
                mod direct_graph;
                "#,
            ),
            (
                "src/engine/direct_plans.rs",
                "use g2cf_exec::runtime::BaseSession as api;",
            ),
            (
                "src/engine/demo.rs",
                "mod detail;\nuse g2cf_exec::runtime::DemoSession;\nuse std::mem as api;\n\
                 fn probe() { let _ = api::size_of::<u32>(); }",
            ),
            (
                "src/engine/detail.rs",
                "use g2cf_exec::runtime::NestedSession;",
            ),
            (
                "src/engine/graph_demo.rs",
                "use g2cf_exec::runtime::GraphSession;",
            ),
        ],
    );
    let bad = engine_violations(&tree, false);
    assert_eq!(bad.len(), 4, "{bad:#?}");
    for expected in [
        "src/engine/direct_plans.rs:1 [engine::direct_plans] -> g2cf_exec::runtime::BaseSession",
        "src/engine/demo.rs:2 [engine::direct_plans] -> g2cf_exec::runtime::DemoSession",
        "src/engine/detail.rs:1 [engine::direct_plans::detail] -> g2cf_exec::runtime::NestedSession",
        "src/engine/graph_demo.rs:1 [engine::direct_graph] -> g2cf_exec::runtime::GraphSession",
    ] {
        let expected = format!("{expected}: device dependency in planning or contracts");
        assert!(bad.contains(&expected), "missing {expected} in {bad:#?}");
    }
}

#[test]
fn inline_conditional_path_walks_both_child_directories() {
    let tree = fixture(
        "src/lib.rs",
        &[
            ("src/lib.rs", "mod engine;"),
            ("src/engine.rs", "mod qwen3; mod qwen4 {}"),
            (
                "src/engine/qwen3.rs",
                r#"
            #[cfg_attr(feature = "demo", path = "alt")]
            mod tests { mod hooks; }
        "#,
            ),
            (
                "src/engine/qwen3/tests/hooks.rs",
                "use crate::engine::qwen4::DefaultHook;",
            ),
            (
                "src/engine/alt/hooks.rs",
                "use crate::engine::qwen4::DemoHook;",
            ),
        ],
    );
    let bad = engine_violations(&tree, false);
    assert_eq!(bad.len(), 2, "{bad:#?}");
    for (file, name) in [
        ("src/engine/qwen3/tests/hooks.rs", "DefaultHook"),
        ("src/engine/alt/hooks.rs", "DemoHook"),
    ] {
        let expected = format!(
            "{file}:1 [engine::qwen3::tests::hooks] -> engine::qwen4::{name}: sibling family dependency"
        );
        assert!(bad.contains(&expected), "missing {expected} in {bad:#?}");
    }
}

#[test]
fn mutually_exclusive_feature_imports_do_not_mix_aliases() {
    let tree = fixture(
        "src/lib.rs",
        &[(
            "src/lib.rs",
            r#"
        mod neutral { pub fn run() {} }
        mod facade { pub use crate::switch::run as execute; }
        mod switch {
            #[cfg(all(feature = "demo", unix))]
            pub use crate::engine::qwen4::run;
            #[cfg(not(feature = "demo"))]
            pub use crate::neutral::run;
        }
        mod engine {
            mod qwen4 { pub fn run() {} }
            mod qwen3 {
                #[cfg(not(feature = "demo"))]
                use crate::facade::execute;
                #[cfg(feature = "demo")]
                mod active { use crate::facade::execute; }
            }
        }
    "#,
        )],
    );
    let bad = engine_violations(&tree, false);
    assert_eq!(bad.len(), 1, "{bad:#?}");
    assert!(
        bad.iter().any(|edge| edge
            .ends_with("[engine::qwen3::active] -> engine::qwen4::run: sibling family dependency")),
        "{bad:#?}"
    );
}

#[test]
fn wildcard_exports_cannot_hide_a_family_dependency() {
    let tree = fixture(
        "src/lib.rs",
        &[(
            "src/lib.rs",
            r#"
        mod facade {
            use crate::engine::qwen4 as sibling;
            pub(crate) use sibling::*;
            pub(crate) use crate::neutral::*;
        }
        mod neutral { pub fn shared() {} }
        mod engine {
            pub mod qwen4 { pub fn execute() {} }
            mod qwen3 { use crate::facade::execute; }
        }
    "#,
        )],
    );
    let bad = engine_violations(&tree, false);
    assert_eq!(
        bad,
        BTreeSet::from([
            "src/lib.rs:4 [facade] -> engine::qwen4: wildcard re-export crosses model ownership"
                .to_owned(),
            "src/lib.rs:10 [engine::qwen3] -> engine::qwen4::execute: sibling family dependency"
                .to_owned(),
        ])
    );
}

#[test]
fn external_globs_and_type_aliases_cannot_hide_runtime_or_family_types() {
    let tree = fixture(
        "src/lib.rs",
        &[(
            "src/lib.rs",
            r#"
        mod facade {
            pub use g2cf_exec::runtime::dag::*;
            use crate::engine::qwen4::Shape as Family;
            pub type Layout = Family;
            pub(crate) type Session = g2cf_exec::runtime::dag::DagSession;
        }
        mod engine {
            mod direct_prompt {
                use crate::facade::{DagSession, Layout};
                use crate::facade::Session;
            }
        }
    "#,
        )],
    );
    let bad = engine_violations(&tree, false);
    assert_eq!(bad.len(), 3, "{bad:#?}");
    for (line, path) in [
        (10, "g2cf_exec::runtime::dag::DagSession"),
        (10, "engine::qwen4::Shape"),
        (11, "g2cf_exec::runtime::dag::DagSession"),
    ] {
        let expected = format!("src/lib.rs:{line} [engine::direct_prompt] -> {path}:");
        assert!(bad.iter().any(|e| e.starts_with(&expected)), "{bad:#?}");
    }
}

#[test]
fn explicit_reexports_shadow_globs_only_when_enabled() {
    let tree = fixture(
        "src/lib.rs",
        &[(
            "src/lib.rs",
            r#"
        mod bridge { pub use crate::engine::qwen4::{Shape, Rows}; }
        mod facade {
            pub use crate::bridge::*;
            pub use crate::neutral::Shape;
            #[cfg(feature = "demo")]
            pub use crate::neutral::Rows;
        }
        mod engine {
            mod direct_prompt {
                use crate::facade::Shape;
                #[cfg(feature = "demo")]
                use crate::facade::Rows;
                #[cfg(not(feature = "demo"))]
                use crate::facade::Rows;
            }
        }
    "#,
        )],
    );
    assert_eq!(
        engine_violations(&tree, false),
        BTreeSet::from([
            "src/lib.rs:15 [engine::direct_prompt] -> engine::qwen4::Rows: sibling family dependency".to_owned()
        ])
    );
}

#[test]
fn local_types_and_complementary_bindings_take_precedence_over_globs() {
    let tree = fixture(
        "src/lib.rs",
        &[(
            "src/lib.rs",
            r#"
        mod bridge { pub use crate::engine::qwen4::{Shape, Rows, Partial}; }
        mod facade {
            pub use crate::bridge::*;
            pub struct Shape;
            #[cfg(feature = "demo")]
            pub use crate::neutral::Rows;
            #[cfg(not(feature = "demo"))]
            pub use crate::fallback::Rows;
            #[cfg(all(feature = "demo", feature = "extra"))]
            pub use crate::neutral::Partial;
            #[cfg(not(feature = "demo"))]
            pub use crate::fallback::Partial;
        }
        mod engine {
            mod direct_prompt { use crate::facade::{Shape, Rows, Partial}; }
        }
    "#,
        )],
    );
    let bad = engine_violations(&tree, false);
    assert_eq!(bad.len(), 1, "{bad:#?}");
    assert!(
        bad.first().unwrap().ends_with(
            "[engine::direct_prompt] -> engine::qwen4::Partial: sibling family dependency"
        ),
        "{bad:#?}"
    );
}

#[test]
fn absolute_sdk_paths_ignore_local_aliases() {
    let tree = fixture(
        "src/lib.rs",
        &[(
            "src/lib.rs",
            r#"
        mod facade {
            use crate::neutral as g2cf_exec;
            pub type Live = ::g2cf_exec::runtime::dag::DagSession;
        }
        mod engine {
            mod direct_prompt {
                use crate::neutral as g2cf_exec;
                use g2cf_exec::runtime::dag::Local;
                use ::g2cf_exec::runtime::dag::{DagBinder, DagSession};
                use crate::facade::Live;
                fn handle(_: ::g2cf_exec::runtime::dag::PreparedDag) {}
                trait Marker {}
                impl Marker for ::g2cf_exec::runtime::dag::DagSession {}
            }
        }
    "#,
        )],
    );
    let bad = engine_violations(&tree, false);
    assert_eq!(bad.len(), 5, "{bad:#?}");
    for (line, name) in [
        (10, "DagBinder"),
        (10, "DagSession"),
        (11, "DagSession"),
        (12, "PreparedDag"),
        (14, "DagSession"),
    ] {
        let edge = format!(
            "src/lib.rs:{line} [engine::direct_prompt] -> g2cf_exec::runtime::dag::{name}:"
        );
        assert!(bad.iter().any(|e| e.starts_with(&edge)), "{bad:#?}");
    }
}

#[test]
fn absolute_sdk_expressions_after_match_and_in_ignore_local_aliases() {
    let tree = fixture(
        "src/lib.rs",
        &[(
            "src/lib.rs",
            r#"
        mod engine {
            mod direct_prompt {
                use crate::neutral as g2cf_exec;
                fn check() {
                    match ::g2cf_exec::runtime::signal_restore_status() { _ => {} }
                    'scan: for _ in ::g2cf_exec::runtime::signal_restore_status() { break 'scan; }
                    match g2cf_exec::local() { _ => {} }
                }
            }
        }
    "#,
        )],
    );
    let bad = engine_violations(&tree, false);
    assert_eq!(bad.len(), 2, "{bad:#?}");
    for line in [6, 7] {
        let edge = format!("src/lib.rs:{line} [engine::direct_prompt] -> g2cf_exec::runtime::signal_restore_status: device dependency in planning or contracts");
        assert!(bad.contains(&edge), "{bad:#?}");
    }
}

#[test]
fn a_named_field_struct_does_not_shadow_a_glob_function_call() {
    let tree = fixture(
        "src/lib.rs",
        &[(
            "src/lib.rs",
            r#"
        mod bridge { pub use crate::engine::qwen4::{Shape, Tuple, local}; }
        mod facade {
            pub use crate::bridge::*;
            pub struct Shape { pub rows: usize }
            pub struct Tuple(pub usize);
            pub fn local() {}
        }
        mod engine {
            pub mod qwen4 {
                pub fn Shape() {}
                pub fn Tuple(_: usize) {}
                pub fn local() {}
            }
            mod direct_prompt {
                fn probe() {
                    let _: crate::facade::Shape = crate::facade::Shape { rows: 1 };
                    let _ = crate::facade::Tuple(1);
                    crate::facade::local();
                    crate::facade::Shape();
                }
            }
        }
    "#,
        )],
    );
    assert_eq!(
        engine_violations(&tree, false),
        BTreeSet::from([
            "src/lib.rs:20 [engine::direct_prompt] -> engine::qwen4::Shape: sibling family dependency"
                .to_owned()
        ])
    );
}

#[test]
fn public_glob_chains_resolve_named_re_exports() {
    let tree = fixture(
        "src/lib.rs",
        &[(
            "src/lib.rs",
            r#"
        mod bridge {
            pub use crate::engine::qwen4::run;
            pub fn shared() {}
        }
        mod relay { pub use crate::bridge::*; }
        mod facade { pub use crate::relay::*; }
        mod engine {
            pub mod qwen4 { pub fn run() {} }
            mod qwen3 {
                fn probe() {
                    crate::facade::shared();
                    crate::facade::run();
                }
            }
        }
    "#,
        )],
    );
    let bad = engine_violations(&tree, false);
    assert_eq!(
        bad,
        BTreeSet::from([
            "src/lib.rs:13 [engine::qwen3] -> engine::qwen4::run: sibling family dependency"
                .to_owned()
        ])
    );
}

#[test]
fn feature_constraints_apply_inside_function_bodies() {
    let tree = fixture(
        "src/lib.rs",
        &[(
            "src/lib.rs",
            r#"
        mod neutral { pub fn run() {} }
        mod facade {
            #[cfg(feature = "demo")]
            pub use crate::engine::qwen4::run;
            #[cfg(not(feature = "demo"))]
            pub use crate::neutral::run;
        }
        mod engine {
            pub mod qwen4 { pub fn run() {} }
            mod qwen3 {
                #[cfg(not(feature = "demo"))]
                pub(crate) async unsafe fn fallback<F: Fn() -> u32>() {
                    if true { crate::facade::run(); }
                }
                #[cfg(feature = "demo")]
                fn enabled() {
                    crate::facade::run();
                }
                fn either() {
                    crate::facade::run();
                }
            }
        }
    "#,
        )],
    );
    let bad = engine_violations(&tree, false);
    assert_eq!(
        bad,
        BTreeSet::from([
            "src/lib.rs:18 [engine::qwen3] -> engine::qwen4::run: sibling family dependency"
                .to_owned(),
            "src/lib.rs:21 [engine::qwen3] -> engine::qwen4::run: sibling family dependency"
                .to_owned(),
        ])
    );
}

#[test]
fn openrattle_checks_topic_edges_and_c_symbol_ownership() {
    let host = fixture(
        "rattle/src/lib.rs",
        &[
            (
                "rattle/src/lib.rs",
                r#"
            pub mod files;
            pub mod model_spec {
                use crate::json::Parsed;
                extern crate gaudium_card as neutral;
                use neutral::synapse::graph::GraphBuilder;
                extern "C" {
                    #[link_name = "gr_jpeg"]
                    fn layout();
                    fn gr_missing();
                }
            }
            pub use files::json;
        "#,
            ),
            ("rattle/src/files.rs", "pub mod json {}"),
        ],
    );
    let rattle = fixture(
        "rattle/rt/src/lib.rt",
        &[
            (
                "rattle/rt/src/lib.rt",
                r#"
            mod files;
            use files::json;
            mod media;
            mod model_text {
                use crate::json::Node;
                use super::helper::Image as WrongOwner;
            }
            mod helper { pub use super::media as Image; }
        "#,
            ),
            ("rattle/rt/src/files.rt", "pub mod json {}"),
            (
                "rattle/rt/src/media.rt",
                r#"pub extern "C" fn gr_jpeg() {}"#,
            ),
        ],
    );
    let mut bad = rattle_import_violations(&host, "rattle/src/");
    bad.extend(rattle_import_violations(&rattle, "rattle/rt/src/"));
    bad.extend(binding_violations(&host, &rattle));
    for expected in [
        "[model_spec] -> gaudium_card::synapse::graph::GraphBuilder:",
        "[model_text] -> media:",
        "[model_spec] -> gr_jpeg: C binding belongs to rattle/rt/src/media.rt [media]",
        "[model_spec] -> gr_missing: C binding has no OpenRattle export",
    ] {
        assert!(
            bad.iter().any(|e| e.contains(expected)),
            "missing {expected} in {bad:#?}"
        );
    }
    assert!(
        bad.iter().all(|e| !e.contains("files::json")
            && !e.contains("gr_jpeg: OpenRattle export has no Rust binding")),
        "{bad:#?}"
    );
}

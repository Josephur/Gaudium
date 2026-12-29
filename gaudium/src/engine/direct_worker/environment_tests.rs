//! Keep the worker's explicit environment in step with production reads. Match whole
//! literals, including names held in constants and passed to helpers, as the help test does.
use super::{settings_from, LOCAL_DIAGNOSTICS};
use std::{collections::BTreeMap, ffi::OsStr, fs, path::Path, process::Command};

#[path = "../../../tests/support/source_literals.rs"]
mod source;
use source::{is_env_name, is_project_name, is_test_file, literals, source_files};

fn direct_source(path: &Path) -> bool {
    if let Ok(file) = path.strip_prefix("src/engine") {
        return file.starts_with("shared")
            || file.starts_with("multi_card")
            || file.starts_with("qwen4/ple_storage.rs")
            || file == Path::new("host_table.rs")
            || file.components().any(|c| {
                let part = c.as_os_str().to_string_lossy();
                matches!(part.as_ref(), "direct" | "direct.rs") || part.starts_with("direct_")
            });
    }
    path.starts_with("card/src/live_report") || path.starts_with("card/src/synapse") || path.starts_with("base/src")
}

// A missing switch requires an explicit decision. Never inherit every GAUDIUM_*
// variable: the parent owns the card grant, launcher and authenticated profile.
fn left_out(key: &str) -> Option<&'static str> {
    Some(match key {
        k if LOCAL_DIAGNOSTICS.contains(&k) => "process-local timing or private capture, warned at spawn",
        "GAUDIUM_DIRECT_ROUTED_PROFILE" | "GAUDIUM_DIRECT_STOCK_CONFIG" => "parent selects the authenticated SCAL profile",
        "GAUDIUM_CARDS" | "GAUDIUM_CARD_LAUNCH" | "GAUDIUM_LANE_SPREAD" => "parent places the workers",
        "GAUDIUM_CARD_BOARD" | "GAUDI_CARD_STAGE_RANK" | "GAUDI_CARD_WORLD_SIZE" | "GAUDI_CARD_PCI" => "assigned per seat, never inherited",
        "GAUDIUM_LANE_STORES" => "only read for multiple lanes, whose batch launcher inherits the environment",
        "GAUDIUM_ACQUIRE_RETRIES" | "GAUDIUM_PIN_STALL_S" => "Synapse device acquisition and pinning, not Direct SCAL",
        "GAUDIUM_SYNAPSE_LIB" | "GAUDIUM_RECIPE_CACHE" | "GAUDIUM_GC_SET" | "GAUDIUM_GC_ONLY" | "GAUDIUM_GC_TRACE" => "Synapse runtime and graph compiler",
        "GAUDIUM_MODEL" | "GAUDIUM_KERNELS" => "test inputs, the parent sends explicit model and kernel paths",
        "GAUDIUM_H6" => "image launcher input, the Qwen worker gets a verified coefficient descriptor",
        "GAUDIUM_IMAGE_F32_ATTENTION" | "GAUDIUM_IMAGE_REPLAY" => "the image worker runs in the parent process",
        "GAUDIUM_SHARED_TABLES" => "worker table handles assigned by the parent",
        k if k.ends_with("_ELF") => "graph compiler overrides, Direct authenticates pinned objects",
        "GAUDIUM_NEMO_ASYNC_BORDERS" | "GAUDIUM_NEMO_NO_DECODE_CACHE" | "GAUDIUM_NEMO_PREPARE_AHEAD"
        | "GAUDIUM_NEMO_PREWARM" | "GAUDIUM_NEMO_PROFILE" => "separate NemoChonk stage launcher",
        "GAUDIUM_NEMO_WIDE_COMMANDS" => "parent chooses the command area, its NemoChonk stage workers start on that profile",
        "GAUDIUM_PREFILL" => "parent resolves graph prefill options",
        "GAUDIUM_CIRCUIT_BREAKER_TEST_NAN" => "fault injection must stay out of the worker",
        "GAUDIUM_MG_DRAFT_DEBUG" | "GAUDIUM_MG_KERNELS" | "GAUDIUM_MG_FP8_TRACE" | "GAUDIUM_MG_LANE_PAGES"
        | "GAUDIUM_MG_PF_PAIR" | "GAUDIUM_MG_PF_PROF" | "GAUDIUM_MG_TIMING" | "GAUDIUM_PAGES_BENCH"
        | "GAUDIUM_PAGES_BENCH_DENSE" => "Muse worker inherits the environment",
        "GAUDIUM_IK_APPS" => "Inkling batch worker inherits the environment",
        _ => return None,
    })
}

#[test]
fn every_direct_setting_is_forwarded_or_explained() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    for tree in ["src/engine", "card/src", "base/src"] {
        source_files(&root.join(tree), &["rs"], &mut files);
    }
    let mut names = BTreeMap::new();
    for file in &files {
        let path = file.strip_prefix(root).unwrap();
        if is_test_file(path) || !direct_source(path) {
            continue;
        }
        for lit in literals(&fs::read_to_string(file).unwrap(), false) {
            if !lit.in_test && is_env_name(&lit.text) && is_project_name(&lit.text) {
                names.entry(lit.text).or_insert(path);
            }
        }
    }
    for name in ["GAUDIUM_DIRECT_PROMPT_LOOKUP", "GAUDIUM_Q4_DIRECT_PROMPT_BLOCK", "GAUDIUM_LIVE_ROOT", "GAUDI_CARD_NO_HBM_REPORT"] {
        assert!(names.contains_key(name), "missing source for {name}");
    }
    for profile in [None, Some(Path::new("/mock-profile"))] {
        let unset = settings_from(Command::new("unused"), profile, |_| None);
        assert!(!unset.get_envs().any(|(k, _)| k.to_str().is_some_and(is_project_name)));
        let child = settings_from(Command::new("unused"), profile, |_| Some("0".into()));
        let passed: BTreeMap<_, _> = child.get_envs().collect();
        let mut missing = Vec::new();
        for (key, path) in &names {
            let value = passed.get(OsStr::new(key));
            if let Some(reason) = left_out(key) {
                assert!(!reason.is_empty() && value.is_none(), "{key} must stay local: {reason}");
            } else if value != Some(&Some(OsStr::new("0"))) {
                missing.push(format!("{key} ({})", path.display()));
            }
        }
        assert!(missing.is_empty(), "forward these or explain why they stay local:\n{}", missing.join("\n"));
    }
}

#[test]
fn mixed_server_preserves_inherited_and_staged_worker_settings() {
    use crate::engine::{direct_load::packing, direct_owner, first_scales, multi_card::seat, qwen3::Qwen3Config};
    const TEST: &str = "engine::direct_worker::environment_tests::mixed_server_preserves_inherited_and_staged_worker_settings";
    const KEY: &str = "HABANA_SCAL_BIN_PATH";
    if !crate::kernels::mixed_server_child(TEST) {
        return;
    }
    let original = std::env::var(KEY).ok();
    let cfg = Qwen3Config::new("model".into(), "kernels".into());
    packing::configure(7).unwrap();
    let exe = Path::new("/proc/self/exe");
    for worker in [
        seat::program(&cfg).unwrap(),
        seat::launcher_command("run {pci}", "card", None, exe).unwrap(),
        first_scales::calibration_command(Command::new(exe), &cfg, "--q3-direct", Path::new("h6"), Path::new("table")),
    ] {
        assert_eq!(worker.get_envs().any(|(k, v)| k == KEY && v.is_none()), original.is_none());
        assert!(worker.get_envs().any(|(k, v)| k == packing::ENV && v == Some(std::ffi::OsStr::new("7"))));
    }
    assert!(std::env::var_os(packing::ENV).is_none());
    for route in ["inherited", "stock", "routed", "staged"] {
        for filtered in [false, true] {
            let mut child = Command::new("/usr/bin/env");
            if filtered {
                child = settings_from(child, None, |key| {
                    if key == KEY && original.is_none() { Some(".".into()) } else { std::env::var_os(key) }
                });
            } else {
                if original.is_none() {
                    child.env(KEY, ".");
                }
                child = gaudium_base::environment::child(child);
            }
            match route {
                "inherited" => {}
                "stock" => direct_owner::stock_environment(&mut child).unwrap(),
                "routed" => assert!(direct_owner::routed_environment(&mut child, 1).unwrap().is_none()),
                _ => direct_owner::profile_environment(&mut child, Path::new("/staged")),
            }
            let result = child.output().unwrap();
            assert!(result.status.success());
            let vars = String::from_utf8(result.stdout).unwrap();
            let (config, path) = if route == "staged" {
                ("/staged/config.json", Some("/staged/images"))
            } else {
                ("stock.json", original.as_deref())
            };
            assert!(vars.lines().any(|line| line == format!("SCAL_CFG_OVERRIDE_PATH={config}")));
            assert_eq!(vars.lines().find_map(|s| s.strip_prefix("HABANA_SCAL_BIN_PATH=")), path);
        }
    }
}

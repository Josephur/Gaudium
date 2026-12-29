//! No request waits for the log (#1082).
//!
//! `eprintln!` returns once the line is written, and a log on a busy disk takes seconds for that. So
//! the code that serves requests gives its lines to `log_behind!`. This test reads that code and fails
//! for a direct write that is not in one of the lists below. The files of the older graph engine
//! ([`WAVE`]) are not looked at: no work goes into it any more.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

#[path = "support/ownership_tokens.rs"]
mod ownership_tokens;
#[path = "support/production_code.rs"]
mod production_code;
use ownership_tokens::Tok;
use production_code::production;

const ROOTS: &[&str] = &["src/cache_ram", "src/engine", "src/server"];

/// The older graph engine.
const WAVE: &[&str] = &[
    "src/engine/draft_shortlist/",
    "src/engine/fp8_",
    "src/engine/insight/mod.rs",
    "src/engine/kv8.rs",
    "src/engine/layer_skip.rs",
    "src/engine/lm_head.rs",
    "src/engine/mme_moe/",
    "src/engine/moe_rt.rs",
    "src/engine/mtp.rs",
    "src/engine/prof_rt.rs",
    "src/engine/qwen3.rs",
    "src/engine/qwen3/prefill.rs",
    "src/engine/qwen3/vision_hooks.rs",
    "src/engine/qwen3_",
    "src/engine/qwen4/lanes.rs",
    "src/engine/qwen4/mod.rs",
    "src/engine/qwen4/ple_storage.rs",
    "src/engine/request_reset.rs",
    "src/engine/shared/drafts/",
    "src/engine/spec.rs",
    "src/engine/spec/",
    "src/engine/tree_step.rs",
];

/// Commands, Rapid and measurements, which serve nobody, and what only a diagnostic switch prints.
const COMMANDS: &[&str] = &[
    "src/engine/direct_owner/command/",
    "src/engine/direct_pages/bench",
    "src/engine/direct_trace.rs",
    "src/engine/gemma4/direct/runtime/rapid.rs",
    "src/engine/inkling2/direct/cli.rs",
    "src/engine/insight/calibrate.rs",
    "src/engine/nemochonk/cards/direct_stage/decode/residency.rs",
    "src/engine/nemochonk/cards/lossless/admission.rs",
    "src/engine/nemochonk/sparse/card_tests/",
    "src/engine/qwen3/direct/runtime/rapid.rs",
    "src/engine/qwen4/direct/decode/profile.rs",
    "src/engine/qwen4/direct/nic_profile.rs",
    "src/engine/qwen4/direct/v5",
    "src/engine/qwen_image/cli.rs",
    "src/engine/qwen_image/rapid.rs",
    "src/engine/rapid",
];

/// Functions that run while a model loads or closes, by their usual names.
const AT_LOAD: &[&str] = &["attach", "build", "close", "drop", "load", "new", "open", "prepare", "start"];
/// ... and by the first word of a longer one.
const AT_LOAD_WORDS: &[&str] = &["build_", "load_", "open_", "prepare_"];

/// Other functions that run before the first request, or behind the last one: file, functions and how many
/// lines each writes. Some of them go on to serve, so a line more needs a look.
const NO_REQUEST_WAITS: &[(&str, &[(&str, usize)])] = &[
    ("src/engine/direct_close.rs", &[("closed", 1)]),
    ("src/engine/direct_experts/reports.rs", &[("begin", 1)]),
    ("src/engine/direct_files.rs", &[("with_slots", 1)]),
    ("src/engine/direct_hbm.rs", &[("room_for", 1)]),
    ("src/engine/direct_host.rs", &[("lanes_of", 1), ("share_now", 1)]),
    ("src/engine/direct_left.rs", &[("collect_later", 1), ("look_after", 1), ("outlive", 1), ("wait_within", 1)]),
    ("src/engine/direct_load/packing.rs", &[("buffers", 1)]),
    ("src/engine/direct_owner.rs", &[("choose_for_lanes", 1)]),
    ("src/engine/direct_prefix.rs", &[("with_parking", 1)]),
    ("src/engine/direct_state.rs", &[("disk", 1)]),
    ("src/engine/direct_worker.rs", &[("settings_for", 1)]),
    ("src/engine/first_scales.rs", &[("ensure_by", 2)]),
    ("src/engine/gemma4/direct/runtime.rs", &[("stage", 1)]),
    ("src/engine/gemma4/direct/worker.rs", &[("start_with_grant", 1)]),
    ("src/engine/insight/direct.rs", &[("report", 1)]),
    ("src/engine/insight/direct/observer/gather.rs", &[("skip", 1)]),
    ("src/engine/insight/direct/stock.rs", &[("nic_profile", 1)]),
    ("src/engine/mem_report.rs", &[("matches_plan", 1)]),
    ("src/engine/mod.rs", &[("run_direct_worker", 1)]),
    ("src/engine/multi_card/seat.rs", &[("on_each", 1)]),
    ("src/engine/multi_card/worker/serve.rs", &[("serve_card_worker_with", 1)]),
    ("src/engine/muse_glimmer/direct/batch.rs", &[("bind_taps", 1), ("run_cli", 1)]),
    ("src/engine/muse_glimmer/direct/engine.rs", &[("park_for", 1)]),
    ("src/engine/muse_glimmer/direct/joint.rs", &[("all", 1)]),
    ("src/engine/muse_glimmer/direct/runtime.rs", &[("fill_in_place", 1), ("profile_decode", 1), ("profile_prefill", 2), ("profile_programs", 6), ("upload_layer", 1), ("upload_lbf16_weights", 1)]),
    ("src/engine/nemochonk/cards/dag_sched.rs", &[("automatic", 1)]),
    ("src/engine/nemochonk/cards/stage_loader/formats.rs", &[("place_with_draft", 1)]),
    ("src/engine/nemochonk/cards/stage_loader/live/stage.rs", &[("upload_stage_weights_with_v2", 1)]),
    ("src/engine/nemochonk/runtime/engine.rs", &[("with_admitted_tiles", 1)]),
    ("src/engine/nemochonk/runtime/engine/commands.rs", &[("plan_commands", 1)]),
    ("src/engine/qwen3/direct/batch.rs", &[("fill", 3)]),
    ("src/engine/qwen3/direct/engine.rs", &[("descriptor", 1)]),
    ("src/engine/qwen3/direct/reuse.rs", &[("disk", 1)]),
    ("src/engine/qwen3/direct/runtime.rs", &[("run", 22)]),
    ("src/engine/qwen3/direct/stream.rs", &[("pack", 3)]),
    ("src/engine/qwen4/direct/batch_worker.rs", &[("start_with_grant", 1)]),
    ("src/engine/qwen4/direct/decode.rs", &[("configure_readback", 2), ("configure_token", 1), ("note_engine", 1), ("run", 5)]),
    ("src/engine/qwen4/direct/decode/speculative.rs", &[("run", 1)]),
    ("src/engine/qwen4/direct/mod.rs", &[("save_private", 1)]),
    ("src/engine/qwen4/direct/multi/live.rs", &[("add_block", 3), ("add_front", 2), ("add_short_forms", 1), ("add_width", 2), ("keep_on_disk", 1), ("kernels", 1), ("note_widths", 3), ("of", 1)]),
    ("src/engine/qwen4/direct/multi/live/block.rs", &[("add_readout", 1), ("plan", 1)]),
    ("src/engine/qwen4/direct/multi/live/lanes.rs", &[("apart", 1), ("feed", 3), ("own_step", 2), ("serve", 1), ("shared_pair", 1), ("shared_step", 1)]),
    ("src/engine/qwen4/direct/multi/live/speculate.rs", &[("joint", 1)]),
    ("src/engine/qwen4/direct/resident.rs", &[("log_schedules", 1)]),
    ("src/engine/qwen4/direct/weights/packed.rs", &[("each_weight", 1), ("upload_with", 1)]),
    ("src/engine/qwen4_ple_ram.rs", &[("background_load_and_scrub", 2)]),
    ("src/engine/qwen_image/direct_flow/replay.rs", &[("report", 1)]),
    ("src/engine/restore_or_read.rs", &[("within", 1)]),
    ("src/engine/shared/nic_profile.rs", &[("probe", 1)]),
    ("src/engine/step_opts.rs", &[("apply_lookup_options", 1)]),
    ("src/server/admission.rs", &[("check_bucket_targets", 1), ("host_cache_of", 3), ("lanes_of", 1), ("launch_checks_with", 3)]),
    ("src/server/direct/aliases.rs", &[("check_memory", 2), ("check_restored_targets", 2), ("choose_probes", 1), ("log_prefill_commit", 1), ("routes_of", 2)]),
    ("src/server/first_load.rs", &[("remember", 1)]),
    ("src/server/fusion.rs", &[("idle_fusion_tick", 1), ("settle", 1)]),
    ("src/server/images.rs", &[("preload", 1)]),
    ("src/server/lifecycle.rs", &[("ensure_loaded_using", 2), ("finish_failed_load", 1)]),
    ("src/server/mod.rs", &[("say_build", 1)]),
    ("src/server/registry.rs", &[("restore_lines", 4), ("restore_with", 1)]),
    ("src/server/shutdown.rs", &[("accept_connections", 1), ("close_all", 1), ("close_in_order", 1), ("log_cert_expiry", 4), ("start_tls", 2)]),
];

/// What a person must find in the log even if the process ends hard: file, function, writes, what they tell.
const FAULTS: &[(&str, &str, usize, &str)] = &[
    ("src/engine/direct_close.rs", "closed_when", 1, "the model closes, and why"),
    ("src/engine/direct_close.rs", "owner_ended", 1, "the owner of the card ended"),
    ("src/engine/direct_close.rs", "route_refused", 1, "a refused route word"),
    ("src/engine/direct_experts/reports.rs", "look_within", 2, "an engine owes its report, before the close"),
    ("src/engine/host_tier.rs", "tell_damaged", 1, "a saved prompt changed in host memory"),
    ("src/engine/insight/direct/lanes.rs", "stop", 1, "the readers stopped"),
    ("src/engine/insight/direct/lanes.rs", "told", 1, "the observatory stopped"),
    ("src/engine/insight/direct/observer.rs", "capture", 2, "the observatory stopped"),
    ("src/engine/insight/direct/observer/lanes.rs", "capture", 6, "the observatory stopped"),
    ("src/engine/insight/direct/observer/lanes.rs", "run_prefixed", 4, "the observatory stopped"),
    ("src/engine/muse_glimmer/direct/engine.rs", "owner_loop", 3, "a refused request, and two lines of the load"),
    ("src/engine/qwen4/direct/multi/live/lanes.rs", "clear_spans", 1, "scores that are not finite"),
    ("src/engine/qwen4/direct/multi/live/request.rs", "run", 2, "rows behind scores that are not finite are cleared"),
    ("src/engine/qwen4_ple_ram.rs", "verify_chunk", 1, "a table changed in host memory"),
    ("src/server/batches/store.rs", "ended", 1, "a batch could not be written"),
    ("src/server/batches/store.rs", "finalize", 2, "a batch could not be written"),
    ("src/server/batches/store.rs", "record", 1, "a batch could not be written"),
    ("src/server/card_queue/client.rs", "finish_release", 1, "the card could not be given back"),
    ("src/server/card_queue/client.rs", "run_tool", 2, "the queue tool failed"),
    ("src/server/card_queue/client.rs", "tick", 1, "the card was lost"),
    ("src/server/fault_exit.rs", "behind_a_panic", 2, "the last words of a fault"),
    ("src/server/fault_exit.rs", "card_closed", 2, "the last words of a fault"),
    ("src/server/fault_exit.rs", "end_replies", 1, "the last words of a fault"),
    ("src/server/fault_exit.rs", "last_words", 1, "the last words of a fault"),
    ("src/server/images.rs", "reply", 1, "a picture failed"),
    ("src/server/images/lanes.rs", "drive", 1, "a picture failed"),
    ("src/server/images/lanes.rs", "render_lanes", 1, "a picture failed"),
    ("src/server/prompt_run.rs", "feed", 1, "the engine is poisoned"),
    ("src/server/prompt_run.rs", "step_request_guard", 1, "an impossible step of a request"),
    ("src/server/turn_prefill.rs", "run", 2, "reading ahead failed"),
    ("src/server/turn_queue.rs", "drive_lanes", 2, "the lanes failed"),
];

fn sources(dir: &Path, out: &mut Vec<String>) {
    let mut entries: Vec<_> = fs::read_dir(dir).unwrap().map(|e| e.unwrap().path()).collect();
    entries.sort();
    for p in entries {
        let name = p.to_str().unwrap().to_owned();
        if p.is_dir() {
            sources(&p, out);
        } else if name.ends_with(".rs") && !name.ends_with("tests.rs") && !name.contains("/tests/") {
            out.push(name);
        }
    }
}

/// How many lines each function writes to the log itself.
fn writes(source: &str) -> BTreeMap<String, usize> {
    let toks = production(source);
    let word = |i: usize| match toks.get(i) {
        Some(Tok::Word(w)) => w.as_str(),
        _ => "",
    };
    let is = |i: usize, c: char| toks.get(i) == Some(&Tok::Punct(c));
    let (mut out, mut function) = (BTreeMap::new(), "");
    for i in 0..toks.len() {
        match word(i) {
            "fn" if !word(i + 1).is_empty() => function = word(i + 1),
            "eprintln" | "eprint" if is(i + 1, '!') => *out.entry(function.to_owned()).or_default() += 1,
            "tell" if is(i + 1, '(') && word(i + 2) == "format_args" => *out.entry(function.to_owned()).or_default() += 1,
            _ => {}
        }
    }
    out
}

fn at_load(function: &str) -> bool {
    AT_LOAD.contains(&function) || AT_LOAD_WORDS.iter().any(|w| function.starts_with(w))
}

#[test]
fn code_that_serves_requests_does_not_wait_for_the_log() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut files = Vec::new();
    ROOTS.iter().for_each(|r| sources(&root.join(r), &mut files));
    assert!(files.len() > 300, "{} files", files.len());
    let listed: Vec<_> = NO_REQUEST_WAITS.iter().flat_map(|&(path, f)| f.iter().map(move |&(function, n)| (path, function, n)))
        .chain(FAULTS.iter().map(|&(path, function, n, _)| (path, function, n))).collect();
    let (mut problems, mut used, mut skipped) = (Vec::new(), Vec::new(), Vec::new());
    for file in &files {
        let path = file.strip_prefix(root.to_str().unwrap()).unwrap().trim_start_matches('/');
        if let Some(p) = WAVE.iter().chain(COMMANDS).find(|p| path.starts_with(*p)) {
            if !writes(&fs::read_to_string(file).unwrap()).is_empty() {
                skipped.push(p);
            }
            continue;
        }
        for (function, n) in writes(&fs::read_to_string(file).unwrap()) {
            if at_load(&function) {
                continue;
            }
            let known = listed.iter().find(|l| l.0 == path && l.1 == function);
            used.extend(known);
            if known.is_none_or(|l| l.2 != n) {
                problems.push(format!("{path}: {function} writes {n} line(s) to the log directly, {} allowed", known.map_or(0, |l| l.2)));
            }
        }
    }
    problems.extend(WAVE.iter().chain(COMMANDS).filter(|p| !skipped.contains(p)).map(|p| format!("{p} is in the list and writes nothing")));
    problems.extend(listed.iter().filter(|l| !used.contains(l)).map(|l| format!("{}: {} is in the list and writes nothing", l.0, l.1)));
    assert!(problems.is_empty(), "use log_behind! where a request waits, or say in this test why not:\n{}", problems.join("\n"));
}

#[test]
fn a_new_direct_write_is_found() {
    let code = "fn a() { eprintln!(\"x\"); crate::log_behind!(\"y\"); }\nfn b() { tell(format_args!(\"z\")); }\n#[cfg(test)]\nmod t { fn c() { eprintln!(\"t\"); } }";
    assert_eq!(writes(code), BTreeMap::from([("a".into(), 1), ("b".into(), 1)]));
    assert!(at_load("open_with_texts") && at_load("load") && !at_load("reload") && !at_load("restore"));
}

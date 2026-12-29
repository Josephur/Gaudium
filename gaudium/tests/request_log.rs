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

/// Other functions that run before the first request, or behind the last one: file and functions.
const NO_REQUEST_WAITS: &[(&str, &[&str])] = &[
    ("src/engine/direct_close.rs", &["closed"]),
    ("src/engine/direct_experts/reports.rs", &["begin"]),
    ("src/engine/direct_files.rs", &["with_slots"]),
    ("src/engine/direct_hbm.rs", &["room_for"]),
    ("src/engine/direct_host.rs", &["lanes_of", "share_now"]),
    ("src/engine/direct_left.rs", &["collect_later", "look_after", "outlive", "wait_within"]),
    ("src/engine/direct_load/packing.rs", &["buffers"]),
    ("src/engine/direct_owner.rs", &["choose_for_lanes"]),
    ("src/engine/direct_prefix.rs", &["with_parking"]),
    ("src/engine/direct_state.rs", &["disk"]),
    ("src/engine/direct_worker.rs", &["settings_for"]),
    ("src/engine/first_scales.rs", &["ensure_by"]),
    ("src/engine/gemma4/direct/runtime.rs", &["stage"]),
    ("src/engine/gemma4/direct/worker.rs", &["start_with_grant"]),
    ("src/engine/insight/direct.rs", &["report"]),
    ("src/engine/insight/direct/observer/gather.rs", &["skip"]),
    ("src/engine/insight/direct/stock.rs", &["nic_profile"]),
    ("src/engine/mem_report.rs", &["matches_plan"]),
    ("src/engine/mod.rs", &["run_direct_worker"]),
    ("src/engine/multi_card/seat.rs", &["on_each"]),
    ("src/engine/multi_card/worker/serve.rs", &["serve_card_worker_with"]),
    ("src/engine/muse_glimmer/direct/batch.rs", &["bind_taps", "run_cli"]),
    ("src/engine/muse_glimmer/direct/engine.rs", &["park_for"]),
    ("src/engine/muse_glimmer/direct/joint.rs", &["all"]),
    ("src/engine/muse_glimmer/direct/runtime.rs", &["fill_in_place", "profile_decode", "profile_prefill", "profile_programs", "upload_layer", "upload_lbf16_weights"]),
    ("src/engine/nemochonk/cards/dag_sched.rs", &["automatic"]),
    ("src/engine/nemochonk/cards/stage_loader/formats.rs", &["place_with_draft"]),
    ("src/engine/nemochonk/cards/stage_loader/live/stage.rs", &["upload_stage_weights_with_v2"]),
    ("src/engine/nemochonk/runtime/engine.rs", &["with_admitted_tiles"]),
    ("src/engine/nemochonk/runtime/engine/commands.rs", &["plan_commands"]),
    ("src/engine/qwen3/direct/batch.rs", &["fill"]),
    ("src/engine/qwen3/direct/engine.rs", &["descriptor"]),
    ("src/engine/qwen3/direct/reuse.rs", &["disk"]),
    ("src/engine/qwen3/direct/runtime.rs", &["run"]),
    ("src/engine/qwen3/direct/stream.rs", &["pack"]),
    ("src/engine/qwen4/direct/batch_worker.rs", &["start_with_grant"]),
    ("src/engine/qwen4/direct/decode.rs", &["configure_readback", "configure_token", "note_engine", "run"]),
    ("src/engine/qwen4/direct/decode/speculative.rs", &["run"]),
    ("src/engine/qwen4/direct/mod.rs", &["save_private"]),
    ("src/engine/qwen4/direct/multi/live.rs", &["add_block", "add_front", "add_short_forms", "add_width", "keep_on_disk", "kernels", "note_widths", "of"]),
    ("src/engine/qwen4/direct/multi/live/block.rs", &["add_readout", "plan"]),
    ("src/engine/qwen4/direct/multi/live/lanes.rs", &["apart", "feed", "own_step", "serve", "shared_pair", "shared_step"]),
    ("src/engine/qwen4/direct/multi/live/speculate.rs", &["joint"]),
    ("src/engine/qwen4/direct/resident.rs", &["log_schedules"]),
    ("src/engine/qwen4/direct/weights/packed.rs", &["each_weight", "upload_with"]),
    ("src/engine/qwen4_ple_ram.rs", &["background_load_and_scrub"]),
    ("src/engine/qwen_image/direct_flow/replay.rs", &["report"]),
    ("src/engine/restore_or_read.rs", &["within"]),
    ("src/engine/shared/nic_profile.rs", &["probe"]),
    ("src/engine/step_opts.rs", &["apply_lookup_options"]),
    ("src/server/admission.rs", &["check_bucket_targets", "host_cache_of", "lanes_of", "launch_checks_with"]),
    ("src/server/direct/aliases.rs", &["check_memory", "check_restored_targets", "choose_probes", "log_prefill_commit", "routes_of"]),
    ("src/server/first_load.rs", &["remember"]),
    ("src/server/fusion.rs", &["idle_fusion_tick", "settle"]),
    ("src/server/images.rs", &["preload"]),
    ("src/server/lifecycle.rs", &["ensure_loaded_using", "finish_failed_load"]),
    ("src/server/mod.rs", &["say_build"]),
    ("src/server/registry.rs", &["restore_lines", "restore_with"]),
    ("src/server/shutdown.rs", &["accept_connections", "close_all", "close_in_order", "log_cert_expiry", "start_tls"]),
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
            if at_load(&function) || NO_REQUEST_WAITS.iter().any(|(p, f)| *p == path && f.contains(&function.as_str())) {
                continue;
            }
            let fault = FAULTS.iter().find(|f| f.0 == path && f.1 == function);
            used.extend(fault);
            if fault.is_none_or(|f| f.2 != n) {
                problems.push(format!("{path}: {function} writes {n} line(s) to the log directly, {} allowed", fault.map_or(0, |f| f.2)));
            }
        }
    }
    problems.extend(WAVE.iter().chain(COMMANDS).filter(|p| !skipped.contains(p)).map(|p| format!("{p} is in the list and writes nothing")));
    problems.extend(FAULTS.iter().filter(|f| !used.contains(f)).map(|f| format!("{}: {} is in the list and writes nothing", f.0, f.1)));
    assert!(problems.is_empty(), "use log_behind! where a request waits, or say in this test why not:\n{}", problems.join("\n"));
}

#[test]
fn a_new_direct_write_is_found() {
    let code = "fn a() { eprintln!(\"x\"); crate::log_behind!(\"y\"); }\nfn b() { tell(format_args!(\"z\")); }\n#[cfg(test)]\nmod t { fn c() { eprintln!(\"t\"); } }";
    assert_eq!(writes(code), BTreeMap::from([("a".into(), 1), ("b".into(), 1)]));
    assert!(at_load("open_with_texts") && at_load("load") && !at_load("reload") && !at_load("restore"));
}

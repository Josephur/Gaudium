//! Global front-option parsing, runtime configuration, and shared CLI option helpers.

use std::env;
use std::io::{self, Write};
use std::process;

use gaudium::engine::fp8_graph::WeightPrecision;
use gaudium::engine::qwen3::{Qwen3GenParams, KV_CHUNK};

/// Most kept prefix positions `--prefix-cache` accepts (a lane plan multiplies them by the lanes
/// and the slot size in checked arithmetic; far more than any card holds).
pub(super) const MAX_PREFIX_SLOTS: u64 = 4096;

#[derive(Debug, Default)]
struct CommandScan<'a> {
    help: bool,
    mode: Option<&'a str>,
    retired_mode: Option<(i32, &'static str, &'static str)>,
    retired_flag: Option<(i32, &'static str, &'static str)>,
}

fn flag_takes_value(flag: &str) -> bool {
    if flag.starts_with("--dfusion-")
        || gaudium::engine::direct_target::FAMILIES
            .iter()
            .any(|t| flag == t.flag || flag == t.alias)
    {
        return true;
    }
    matches!(
        flag,
        "--model"
            | "--models"
            | "--kernels"
            | "--h6"
            | "--cache-dir"
            | "--out"
            | "--only"
            | "--check"
            | "--prompt"
            | "--system"
            | "--prompt-file"
            | "--prompt-ids"
            | "--prompt-ids-file"
            | "--also-prompt-file"
            | "--also-prompt-ids-file"
            | "--after-prompt-file"
            | "--after-ids-file"
            | "--force-tokens-file"
            | "--score-rows"
            | "--direct-nic"
            | "--q3-direct-nic"
            | "--q4-direct-nic"
            | "--q4-direct-g2r1"
            | "--q4-direct-plan"
            | "--q4-save-prefill"
            | "--q4-resume-prefill"
            | "--q4-save-readout"
            | "--mg-dflash2"
            | "--cards"
            | "--nemochonk-transport"
            | "--precision"
            | "--ple-tier"
            | "--lm-head"
            | "--fp8-act"
            | "--fp8-cache"
            | "--kv-cache"
            | "--indexer-cache"
            | "--kv-scales"
            | "--rope-scaling"
            | "--moe-form"
            | "--moe-cache-mb"
            | "--moe-cache-host-mb"
            | "--moe-cache-tier"
            | "--request-reset"
            | "--prefix-cache"
            | "--prefill"
            | "--embed-batch"
            | "--pooling"
            | "--dump-logprobs"
            | "--max-ctx"
            | "--max-new"
            | "--temperature"
            | "--top-p"
            | "--top-k"
            | "--min-p"
            | "--seed"
            | "--sampling"
            | "--coupled"
            | "--draft-trunc"
            | "--profile-steps"
            | "--prefill-warm"
            | "--image"
            | "--image-raw"
            | "--vision-max-patches"
            | "--vision-host-mb"
            | "--dump-vision-emb"
            | "--audio"
            | "--audio-max-tokens"
            | "--dump-audio-emb"
            | "--repeat"
            | "--spec"
            | "--layer-skip"
            | "--tree"
            | "--draft-model"
            | "--draft-k"
            | "--draft-fp8"
            | "--draft-head"
            | "--draft-fp8-act"
            | "--draft-fp8-calibrate"
            | "--draft-vocab"
            | "--draft-ring"
            | "--draft-gate"
            | "--draft-gate-min"
            | "--draft-gate-cut"
            | "--draft-full-rows"
            | "--draft-share-scratch"
            | "--draft-gate-width"
            | "--draft-block"
            | "--draft-lookup"
            | "--draft-lookup-match"
            | "--draft-lookup-branch"
            | "--draft-lookup-branch-min"
            | "--draft-lookup-branch-rows"
            | "--draft-lookup-branch-low"
            | "--draft-gate-fresh"
            | "--gdn-verify"
            | "--gdn-fast-rows"
            | "--k0-pipeline"
            | "--k0-hold"
            | "--oracle-file"
            | "--oracle-corrupt"
            | "--host"
            | "--port"
            | "--parallel"
            | "--model-ctx"
            | "--model-vision"
            | "--tls-cert"
            | "--tls-key"
            | "--cert-names"
            | "--cert-days"
            | "--api-key"
            | "--build-cache-chunks"
            | "--build-cache-only"
            | "--prepare-recipes"
            | "--cache-max-gb"
            | "--cache-keep-days"
            | "--cache-trim-every"
            | "--check-placement"
    )
}

/// Resolves the command mode and detects retired flags anywhere in the command arguments
/// without consuming or mutating `args`, skipping values of known value-taking options so
/// prompt text or file paths are never mistaken for flags.
fn scan_command(rest: &[String]) -> CommandScan<'_> {
    let mut scan = CommandScan::default();
    if let Some(first) = rest.first().map(String::as_str) {
        if matches!(
            first,
            "--inspect-model"
                | "--compare-weights"
                | "--tokenize"
                | "--detokenize"
                | "--fp8-keep"
                | "--apply-template"
                | "--doctor"
                | "--hpu-smoke"
                | "--probe-copy"
                | "--probe-park-copy"
        ) || first == gaudium::nic::selftest::FLAG
            || first == gaudium::mme::selftest::FLAG
        {
            scan.mode = Some(first);
            return scan;
        }
    }

    let is_vision_suite = rest.first().is_some_and(|a| a == "--vision-suite");
    let mut has_fp8_pack = false;
    let mut has_fp8_cal = false;
    let mut has_kv_cal = false;
    let mut has_make_cert = false;
    let mut has_trim_cache = false;
    let mut has_embed = false;
    let mut has_generate = false;
    let mut has_build_cache = false;
    let mut has_serve = false;

    let mut i = 0usize;
    while i < rest.len() {
        let a = rest[i].as_str();
        if a == "--" {
            if is_vision_suite {
                i += 1;
                continue;
            }
            break;
        }
        match a {
            "--help" | "-h" => scan.help = true,
            "--vision-suite" if i == 0 => {
                i += 1;
            }
            "--make-cert" => {
                has_make_cert = true;
                i += 1;
            }
            "--fp8-pack" => has_fp8_pack = true,
            "--fp8-calibrate" => has_fp8_cal = true,
            "--kv-calibrate" => has_kv_cal = true,
            "--trim-cache" => {
                has_trim_cache = true;
                scan.retired_mode
                    .get_or_insert((2, "TRIM CACHE FAIL", super::direct::RETIRED_TRIM_CACHE));
            }
            "--build-cache" => {
                has_build_cache = true;
                scan.retired_mode
                    .get_or_insert((1, "GENERATE FAIL", super::direct::RETIRED_BUILD_CACHE));
            }
            "--embed" => {
                has_embed = true;
                if rest.get(i + 1).is_some_and(|next| !next.starts_with('-')) {
                    i += 1;
                }
            }
            "--generate" => has_generate = true,
            "--serve" => has_serve = true,
            "--build-cache-chunks" => {
                scan.retired_flag.get_or_insert((
                    1,
                    "GENERATE FAIL",
                    super::direct::RETIRED_BUILD_CACHE_CHUNKS,
                ));
                i += 1;
            }
            "--build-cache-only" => {
                scan.retired_flag.get_or_insert((
                    1,
                    "SERVE FAIL",
                    super::direct::RETIRED_BUILD_CACHE_ONLY,
                ));
                i += 1;
            }
            "--prepare-recipes" => {
                scan.retired_flag.get_or_insert((
                    1,
                    "SERVE FAIL",
                    super::direct::RETIRED_PREPARE_RECIPES,
                ));
                i += 1;
            }
            "--cache-max-gb" | "--cache-keep-days" | "--cache-trim-every" => {
                scan.retired_flag.get_or_insert((
                    1,
                    "SERVE FAIL",
                    super::direct::RETIRED_CACHE_TRIM,
                ));
                i += 1;
            }
            "--mme-buckets-v2" => {
                scan.retired_flag
                    .get_or_insert((2, "FAIL", super::direct::RETIRED_MME_BUCKETS_V2));
            }
            "--q4-step-prefill" => {
                scan.retired_flag
                    .get_or_insert((1, "FAIL", super::direct::RETIRED_STEP));
            }
            other if other == gaudium::synapse::placement::FLAG => {
                scan.retired_flag
                    .get_or_insert((2, "FAIL", super::direct::RETIRED_CHECK_PLACEMENT));
                i += 1;
            }
            other if flag_takes_value(other) => {
                i += 1;
            }
            _ => {}
        }
        i += 1;
    }

    // Match cli/mod.rs dispatch precedence.
    scan.mode = if is_vision_suite {
        Some("--vision-suite")
    } else if has_fp8_pack {
        Some("--fp8-pack")
    } else if has_fp8_cal {
        Some("--fp8-calibrate")
    } else if has_kv_cal {
        Some("--kv-calibrate")
    } else if has_make_cert {
        Some("--make-cert")
    } else if has_trim_cache {
        Some("--trim-cache")
    } else if !has_serve && !has_generate && has_embed {
        Some("--embed")
    } else if !has_serve && (has_generate || has_build_cache) {
        Some("--generate")
    } else if has_serve {
        Some("--serve")
    } else {
        rest.first().map(String::as_str)
    };
    if let Some((code, prefix, msg)) = scan.retired_mode.as_mut() {
        if *msg == super::direct::RETIRED_BUILD_CACHE {
            match scan.mode {
                Some("--vision-suite") => {
                    *code = 2;
                    *prefix = "VISION SUITE FAIL";
                }
                Some("--serve") => *prefix = "SERVE FAIL",
                Some("--embed") => *prefix = "EMBED FAIL",
                _ => {}
            }
        }
    }
    scan
}


/// Parses global front options before the mode flag and configures single-threaded runtime
/// settings. Returns `None` if `--help` or `--version` was already handled, else `Some(direct_front)`.
pub(super) fn parse_and_configure_front(args: &mut Vec<String>) -> Option<bool> {
    // taken from the front (before the mode) so every mode works with it and no later
    // argument, such as a prompt that reads like the flag, is ever taken for it
    // `--no-comm-layer` and the `--flight-recorder` options, in any order
    let original_count = args.len();
    let mut direct_tap_args = 0;
    let mut direct_store_args = 0;
    let mut direct_steer_args = 0;
    let mut edit_args = 0;
    let mut comm_layer_off = false;
    let mut busy_wait = None;
    let mut flight = gaudium::synapse::flight_recorder::FrontOptions::default();
    let mut nic_firmware = None;
    let mut mme_firmware = None;
    let mut patches = gaudium::weight_patch::Options::default();
    let mut nic_options = gaudium::nic::options::FrontOptions::default();
    let mut breaker = gaudium::circuit_breaker::FrontOptions::default();
    let mut park = gaudium::prefix_park::FrontOptions::default();
    let mut prompts = gaudium::prompt_store::FrontOptions::default();
    loop {
        if gaudium::synapse::comm_layer::take_flag(args) {
            comm_layer_off = true;
            continue;
        }
        let before = args.len();
        let direct_tap = matches!(args.get(1).map(String::as_str),
            Some("--context-radar" | "--context-radar-layer" | "--mind-reader" | "--observatory" | "--observatory-trace"));
        let direct_steer = matches!(args.get(1).map(String::as_str), Some("--steer"));
        let edit = args.get(1).is_some_and(|a| a == gaudium::weight_patch::FLAG);
        match patches.take_one(args).and_then(|taken| if taken { Ok(true) } else { nic_options.take_one(args) }) {
            Ok(true) => {
                if direct_tap {
                    direct_tap_args += before - args.len();
                } else if direct_steer {
                    direct_steer_args += before - args.len();
                } else if edit {
                    edit_args += before - args.len();
                }
                continue;
            }
            Ok(false) => {}
            Err(e) => {
                eprintln!("FAIL: {e}");
                process::exit(2);
            }
        }
        match breaker.take_one(args) {
            Ok(true) => continue,
            Ok(false) => {}
            Err(e) => {
                eprintln!("FAIL: {e}");
                process::exit(2);
            }
        }
        match gaudium::synapse::wait_poll::take_flag(args) {
            Ok(Some(us)) => {
                busy_wait = Some(us);
                continue;
            }
            Ok(None) => {}
            Err(e) => {
                eprintln!("FAIL: {e}");
                process::exit(2);
            }
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        match gaudium::engine::direct_load::packing::take_flag(args) {
            Ok(true) => continue,
            Ok(false) => {}
            Err(e) => {
                eprintln!("FAIL: {e}");
                process::exit(2);
            }
        }
        match gaudium::nic::start::take_flag(args) {
            Ok(Some(image)) => {
                nic_firmware = Some(image);
                continue;
            }
            Ok(None) => {}
            Err(e) => {
                eprintln!("FAIL: {e}");
                process::exit(2);
            }
        }
        if args.get(1).is_some_and(|arg| arg == "--mme-buckets-v2") {
            eprintln!("FAIL: {}", super::direct::RETIRED_MME_BUCKETS_V2);
            process::exit(2);
        }
        match gaudium::mme::start::take_flag(args) {
            Ok(Some(image)) => {
                mme_firmware = Some(image);
                continue;
            }
            Ok(None) => {}
            Err(e) => {
                eprintln!("FAIL: {e}");
                process::exit(2);
            }
        }
        if args.get(1).is_some_and(|arg| arg == gaudium::synapse::placement::FLAG) {
            eprintln!("FAIL: {}", super::direct::RETIRED_CHECK_PLACEMENT);
            process::exit(2);
        }
        match flight.take_one(args).and_then(|took| {
            if took {
                Ok(true)
            } else {
                park.take_one(args)
            }
        }) {
            Ok(true) => continue,
            Ok(false) => {}
            Err(e) => {
                eprintln!("FAIL: {e}");
                process::exit(2);
            }
        }
        match prompts.take_one(args) {
            Ok(true) => {
                // (a standalone Direct owner takes these too)
                direct_store_args += before - args.len();
                continue;
            }
            Ok(false) => break,
            Err(e) => {
                eprintln!("FAIL: {e}");
                process::exit(2);
            }
        }
    }
    // Resolve the command and validate retired flags and Direct front-option rules
    // before any runtime configuration or firmware staging side effects.
    let direct_front = args.len()
        + direct_tap_args
        + direct_store_args
        + direct_steer_args
        // (a Direct load under --generate reads the edited weights itself)
        + if args.get(1).is_some_and(|a| a == "--generate") { edit_args } else { 0 }
        == original_count;
    let scan = scan_command(&args[1..]);
    if scan.help {
        super::usage::print_usage();
        return None;
    }
    if args.len() == 2 && (args[1] == "--version" || args[1] == "-V") {
        println!("gaudium {}", gaudium::version());
        return None;
    }
    if let Some((code, prefix, msg)) = scan.retired_mode.or(scan.retired_flag) {
        eprintln!("{prefix}: {msg}");
        process::exit(code);
    }
    let mode = scan.mode;
    // Direct never stages compute firmware through the graph runtime. This
    // guard also applies when checkpoint metadata selects every owner.
    if matches!(mode, Some("--serve" | "--generate" | "--embed" | "--fp8-calibrate" | "--kv-calibrate" | "--vision-suite"))
        && (mme_firmware.is_some() || nic_firmware.is_some())
    {
        eprintln!("FAIL: Direct requires a verified deployment without global runtime options for firmware");
        process::exit(2);
    }
    if mode == Some("--vision-suite")
        && args.len() + direct_tap_args + direct_steer_args != original_count
    {
        eprintln!("FAIL: Direct --vision-suite supports only Direct tap/steering front options (--context-radar, --context-radar-layer, --mind-reader, --steer); watchdog, wait, recorder and other global runtime controls are unsupported");
        process::exit(2);
    }
    if matches!(mode, Some("--embed" | "--fp8-calibrate"))
        && (!direct_front || direct_steer_args > 0 || direct_tap_args > 0 || direct_store_args > 0)
    {
        eprintln!("FAIL: Direct embeddings and calibration require a standalone command without global runtime options");
        process::exit(2);
    }
    if (env::var_os("GAUDIUM_Q4_CAPTURE_W12").is_some() || env::var_os("GAUDIUM_Q4_CAPTURE_HOT").is_some())
        && (!cfg!(all(target_os = "linux", target_arch = "x86_64"))
            || mode != Some("--generate"))
    {
        eprintln!("FAIL: Qwen4 capture requires --generate on Linux x86-64");
        process::exit(2);
    }
    let park = match park.finish() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("FAIL: {e}");
            process::exit(2);
        }
    };
    let prompts = match prompts.finish() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("FAIL: {e}");
            process::exit(2);
        }
    };
    let flight = match flight.finish() {
        Ok(f) => f,
        Err(e) => {
            eprintln!("FAIL: {e}");
            process::exit(2);
        }
    };
    if let Err(e) = patches.install(args.get(1).map(String::as_str)) {
        eprintln!("FAIL: {e}");
        process::exit(2);
    }
    if comm_layer_off {
        // before any mode loads the runtime library, while the process is single-threaded
        gaudium::synapse::comm_layer::switch_off();
    }
    if let Some(cfg) = flight {
        gaudium::synapse::flight_recorder::configure(cfg);
    }
    if let Some(asked) = busy_wait {
        let budget = gaudium::synapse::wait_poll::configure(asked);
        eprintln!("{}", gaudium::synapse::wait_poll::log_line(asked, budget));
    }
    let breaker = match breaker.finish() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("FAIL: {e}");
            process::exit(2);
        }
    };
    if breaker.as_ref().is_some_and(|c| c.nic) && nic_firmware.is_none() {
        eprintln!(
            "FAIL: {} needs {} <image> (and --no-comm-layer)",
            gaudium::circuit_breaker::NIC_FLAG,
            gaudium::nic::start::FLAG
        );
        process::exit(2);
    }
    match nic_options.finish() {
        Ok(mut o) => {
            if o.observatory && !matches!((mode, o.trace.is_some()), (Some("--serve"), false) | (Some("--generate"), true)) {
                eprintln!("FAIL: use --observatory before --serve or --observatory-trace <file> before --generate");
                process::exit(2);
            }
            if o.recorder && nic_firmware.is_none() {
                eprintln!(
                    "FAIL: {} needs {} <image> (and --no-comm-layer)",
                    gaudium::nic::options::RECORDER_FLAG,
                    gaudium::nic::start::FLAG
                );
                process::exit(2);
            }
            o.watchdog = breaker.as_ref().is_some_and(|c| c.nic);
            gaudium::nic::options::configure(o)
        }
        Err(e) => {
            eprintln!("FAIL: {e}");
            process::exit(2);
        }
    }
    if let Some(cfg) = breaker {
        gaudium::circuit_breaker::configure(cfg);
    }
    if !matches!(mode, Some("--serve" | "--generate")) {
        check_tap_files();
    }
    if let Some(image) = nic_firmware {
        // after `--no-comm-layer` took effect, before any mode loads the runtime library
        if let Err(e) = gaudium::nic::start::prepare(&image) {
            eprintln!("FAIL: {e}");
            process::exit(2);
        }
    }
    if let Some(image) = mme_firmware {
        // SAFETY: called during single-threaded startup before any worker thread or
        // `libSynapse.so` loads, and after `nic::start::prepare` so both SCAL patches compose.
        if let Err(e) = unsafe { gaudium::mme::start::prepare(&image) } {
            eprintln!("FAIL: {e}");
            process::exit(2);
        }
    }
    if let Some(opts) = park {
        gaudium::prefix_park::configure(opts);
    }
    if let Some(mut cfg) = prompts {
        cfg.ends = !args.iter().any(|a| a == "--serve");
        gaudium::prompt_store::configure(cfg);
    }
    Some(direct_front)
}

/// Validate local inputs after command parsing, before starting any workers.
pub(super) fn check_tap_files() {
    // every probes file is read at the start: a file the firmware cannot take ends the start,
    // not a model's load, and a server says which probes each model has before it is loaded
    let o = gaudium::nic::options::get();
    for file in o.probes_file.iter().chain(o.probes_by_model.iter().map(|(_, f)| f)) {
        // (probes a model calibrates itself are made and read at its load)
        if gaudium::nic::options::probes_auto(file) {
            continue;
        }
        if let Err(e) = gaudium::nic::probes::load(file) {
            eprintln!("FAIL: {}: {e}", gaudium::nic::options::PROBES_FLAG);
            process::exit(2);
        }
    }
    // and every steering patch, for the same reasons
    for file in o.steer_file.iter().chain(o.steer_by_model.iter().map(|(_, f)| f)) {
        if let Err(e) = gaudium::steer::load(&gaudium::steer::Source::new(file, None)) {
            eprintln!("FAIL: {}: {e}", gaudium::nic::options::STEER_FLAG);
            process::exit(2);
        }
    }
}

/// The families whose `--generate --chat` prompt has a built-in form (the others render the
/// model's own chat template).
pub(super) fn use_builtin_chat_form(family: gaudium::model_spec::ModelFamily, has_template: bool) -> bool {
    use gaudium::model_spec::ModelFamily as F;
    match family {
        // Hybrid checkpoints can set a reasoning effort and open the thought in the
        // prompt. Preserve their one-turn protocol just as the HTTP renderer does.
        F::Qwen35Dense | F::Qwen35Moe => !has_template,
        F::Qwen3 | F::Qwen3Moe | F::Gemma4 | F::Gemma4Assistant => true,
        F::Qwen4Moe | F::Inkling2 | F::MuseGlimmer | F::NemoChonk => false,
    }
}

/// The request of the command line an `--image` belongs to: the first one, or the further
/// token-ID / text request (`--also-prompt-ids-file`, a repeated `--prompt-ids-file`,
/// `--also-prompt-file`) it follows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CliRequest {
    First,
    Ids(usize),
    Text(usize),
}

impl CliRequest {
    /// Index in the run's request list: request 0, the token-ID requests, then the text ones.
    pub(super) fn index(self, n_ids: usize) -> usize {
        match self {
            CliRequest::First => 0,
            CliRequest::Ids(k) => 1 + k,
            CliRequest::Text(k) => 1 + n_ids + k,
        }
    }
}

/// Step taps in generate mode: the request's parameters with a readout tap when a feature on the
/// NIC cores is on, and with a log-probability tap when a capture wants each token's own
/// log-probability as a label (greedy requests: the top-1 probability). A greedy teacher-forced
/// run (`--force-tokens-file`) with no penalty, bias or grammar always has a log-probability tap
/// (returned third, the capture's when there is one): the log-probability of each forced token
/// under the softmax of the whole row, from which its NLL is reported, with the `top` likeliest.
pub(super) fn tapped_params(
    params: &Qwen3GenParams,
    rows: Option<&gaudium::logprobs::RowFile>,
    top: u64,
) -> (
    Qwen3GenParams,
    Option<gaudium::nic::insight::InsightTap>,
    Option<gaudium::logprobs::LogprobTap>,
) {
    let o = gaudium::nic::options::get();
    let mut p = params.clone();
    let tap = (o.radar || o.asks_probes() || o.asks_steer()).then(gaudium::nic::insight::InsightTap::new);
    p.insight = tap.clone();
    if o.capture_dir.is_some() && p.logprobs.is_none() {
        p.logprobs = Some(gaudium::logprobs::LogprobTap::new(1));
    }
    // a teacher-forced run scores its forced tokens from the request's tap (the capture's, if it
    // asked for one: generate mode only fills it, nothing else takes its entries), and only when
    // that readout is the model's own distribution: a greedy row with no penalty, bias or grammar
    // (a sampled row's readout is the sampler's tempered, truncated one)
    let mut nll_tap = None;
    if p.force_tokens.is_some() && p.temperature <= 0.0 && !p.host_picked() {
        nll_tap = Some(
            p.logprobs
                .get_or_insert_with(|| gaudium::logprobs::LogprobTap { rows: rows.cloned(), ..gaudium::logprobs::LogprobTap::new(top) })
                .clone(),
        );
    }
    (p, tap, nll_tap)
}

/// One forced token of `--dump-logprobs`: its place, itself and its row's likeliest tokens, each
/// with its log-probability.
pub(super) fn logprob_line(i: usize, row: &gaudium::logprobs::TokenLogprob) -> String {
    let top: String = row.top.iter().map(|(t, lp)| format!(" {t}:{lp:.6}")).collect();
    format!("LOGPROBS @{i}: {}:{:.6} |{top}", row.token, row.logprob)
}

/// EOS or cancellation can shorten a replay. A free-running suffix can extend it.
pub(super) fn teacher_prefix<'a>(forced: &'a [i32], emitted: &[i32]) -> Result<&'a [i32], String> {
    if let Some(i) = forced.iter().zip(emitted).position(|(f, t)| f != t) {
        return Err(format!(
            "teacher forcing diverged at position {i}: expected {}, emitted {}",
            forced[i], emitted[i]
        ));
    }
    Ok(&forced[..emitted.len().min(forced.len())])
}

/// TODO(rusty-bends-overhaul): every scored position has the requested ID in both
/// the emitted sequence and the probability readout, in order and without gaps.
pub(super) fn teacher_nll_from_logprobs(
    tap: &gaudium::logprobs::LogprobTap,
    prefix: &[i32],
) -> Result<(f64, u64), String> {
    let mut sum = 0.0;
    for (i, &id) in prefix.iter().enumerate() {
        let row = tap
            .pop()
            .ok_or_else(|| format!("teacher forcing missing logprob at position {i}"))?;
        if row.token != id {
            return Err(format!(
                "teacher forcing expected {id} at position {i}, got a logprob for {}",
                row.token
            ));
        }
        sum -= row.logprob;
    }
    // A free-running suffix is outside the score. Empty the per-run tap before reuse.
    while tap.pop().is_some() {}
    Ok((sum, prefix.len() as u64))
}

/// Prints what the features on the NIC cores returned for a request (generate mode).
pub(super) fn print_insight(tap: &gaudium::nic::insight::InsightTap) {
    let idle = tap.wait_idle(std::time::Duration::from_millis(1500));
    let items = tap.drain();
    let (superseded, _) = tap.unused();
    let frames: Vec<&gaudium::nic::insight::RadarFrame> = items
        .iter()
        .filter_map(|i| match i {
            gaudium::nic::insight::Item::Radar(f) => Some(f),
            gaudium::nic::insight::Item::Probes(_) | gaudium::nic::insight::Item::Steer(_) => None,
        })
        .collect();
    let pframes: Vec<&gaudium::nic::insight::ProbeFrame> = items
        .iter()
        .filter_map(|i| match i {
            gaudium::nic::insight::Item::Probes(f) => Some(f),
            gaudium::nic::insight::Item::Radar(_) | gaudium::nic::insight::Item::Steer(_) => None,
        })
        .collect();
    let busy = if idle { "" } else { "; a core was still busy at the end" };
    if let Some(why) = tap.no_readout_reason() {
        eprintln!("[gaudium] NIC-core readouts: some steps gave none: {why}");
    }
    if let Some(set) = gaudium::nic::probes::of_model(None) {
        let rows: usize = pframes.iter().map(|f| f.values.len()).sum();
        let us: f64 = pframes.iter().map(|f| f64::from(f.core_us)).sum();
        eprintln!(
            "[gaudium] mind reader: readouts for {rows} tokens in {} steps ({} steps dropped as stale{busy}); {:.0} us on the core per token ({:.1} us per token and probe)",
            pframes.len(),
            tap.stale_of(gaudium::nic::insight::Feature::Probes),
            us / rows.max(1) as f64,
            us / (rows.max(1) * set.probes.len()) as f64
        );
        // the share of tokens each probe says yes to, and the first tokens' values
        let yes: Vec<String> = set
            .probes
            .iter()
            .enumerate()
            .map(|(p, pr)| {
                let n = pframes.iter().flat_map(|f| f.values.iter()).filter(|v| v[p] > 0.0).count();
                format!("{} {:.0}%", pr.name, 100.0 * n as f64 / rows.max(1) as f64)
            })
            .collect();
        eprintln!("PROBES yes: {}", yes.join(", "));
        if std::env::var("GAUDIUM_RADAR_DUMP").is_ok_and(|v| v == "1") {
            for f in &pframes {
                for (i, row) in f.values.iter().enumerate() {
                    let s: Vec<String> = row.iter().map(|x| format!("{x:.3}")).collect();
                    eprintln!("PROBE-ROW {} {} {}", f.step, f.gen_from + i as u64, s.join(","));
                }
            }
        }
    }
    if let Some(st) = gaudium::nic::options::get().steer_for(None).and_then(|p| gaudium::steer::loaded(&p)) {
        let sframes: Vec<&gaudium::nic::insight::SteerFrame> = items
            .iter()
            .filter_map(|i| match i {
                gaudium::nic::insight::Item::Steer(f) => Some(f),
                gaudium::nic::insight::Item::Radar(_) | gaudium::nic::insight::Item::Probes(_) => None,
            })
            .collect();
        let p = &st.patch;
        let trig = &p.layers[p.trigger];
        // the prompt boundary's frame is of no reply token: it is reported on its own
        let (pframe, sframes): (Vec<_>, Vec<_>) = sframes.into_iter().partition(|f| f.prompt);
        if let Some(f) = pframe.first() {
            let by = f.reading.map(|(i, _)| i);
            let x = f.reading.map_or_else(|| f.dot.first().and_then(|r| r.get(p.trigger)).copied().unwrap_or(0.0), |(_, x)| x);
            eprintln!(
                "[gaudium] steering: the prompt's {} reads {x:.3} at layer {} (threshold {:.3}; mode {}{}); the reply begins with dose {:.3}",
                by.and_then(|i| p.prompt.get(i)).map_or("last token".to_string(), |r| format!("token {} before the last ('{}')", r.back, r.name)),
                trig.layer,
                p.prompt_dir(by).threshold,
                f.mode,
                if f.mode == "auto" { if f.armed { ", armed" } else { ", not armed" } } else { "" },
                f.applied.unwrap_or(0.0)
            );
        }
        let rows: usize = sframes.iter().map(|f| f.dot.len()).sum();
        let us: f64 = sframes.iter().map(|f| f64::from(f.core_us)).sum();
        let over = sframes.iter().flat_map(|f| f.dot.iter()).filter(|r| f64::from(r[p.trigger]) > trig.dir.threshold).count();
        let top = sframes.iter().flat_map(|f| f.dot.iter()).map(|r| r[p.trigger]).fold(f32::NEG_INFINITY, f32::max);
        let sat: u64 = sframes.iter().map(|f| u64::from(f.saturated)).sum();
        let stale = tap.stale_of(gaudium::nic::insight::Feature::Steer);
        eprintln!(
            "[gaudium] steering: readings for {rows} tokens in {} steps ({stale} steps dropped as stale{busy}); {:.0} us on the core per token ({} layers); {over} tokens above the threshold {:.3} of layer {} (highest reading {:.3}); {sat} hidden values at the fixed-point limit",
            sframes.len(),
            us / rows.max(1) as f64,
            p.layers.len(),
            trig.dir.threshold,
            trig.layer,
            if rows > 0 { top } else { 0.0 }
        );
        if std::env::var("GAUDIUM_RADAR_DUMP").is_ok_and(|v| v == "1") {
            for f in &sframes {
                for (i, row) in f.dot.iter().enumerate() {
                    let s: Vec<String> = row.iter().zip(&f.norm[i]).map(|(d, n)| format!("{d:.3}/{n:.3}")).collect();
                    let applied = f.applied.map_or(String::new(), |a| format!(" applied {a:.3}"));
                    eprintln!("STEER-ROW {} {} {} dose {:.3}{applied} {}", f.step, f.gen_from + i as u64, f.mode, f.alpha[i], s.join(","));
                }
            }
        }
    }
    if !gaudium::nic::options::get().radar {
        return;
    }
    let mean_us = frames.iter().map(|f| f64::from(f.core_us)).sum::<f64>() / frames.len().max(1) as f64;
    let stale = tap.stale_of(gaudium::nic::insight::Feature::Radar);
    eprintln!(
        "[gaudium] context radar: {} score sets for this request ({superseded} steps superseded by a later one, {stale} dropped as stale{busy}); {:.0} us on the core per set on average",
        frames.len(),
        mean_us
    );
    for f in frames.iter().rev().take(1).chain(frames.iter().take(1)) {
        let mut top: Vec<(usize, i32)> = f.scores.iter().copied().enumerate().filter(|&(_, s)| s != i32::MIN).collect();
        top.sort_by_key(|&(c, s)| (std::cmp::Reverse(s), c));
        let show: Vec<String> = top.iter().take(6).map(|(c, s)| format!("{c}:{s}")).collect();
        eprintln!(
            "RADAR step {} tokens {}..{} chunks {} of {} positions exp {} core {:.0} us top [{}]",
            f.step,
            f.gen_from,
            f.gen_to,
            f.scores.len(),
            f.chunk_tokens,
            f.exp,
            f.core_us,
            show.join(" ")
        );
    }
    if std::env::var("GAUDIUM_RADAR_DUMP").is_ok_and(|v| v == "1") {
        for f in &frames {
            let s: Vec<String> = f.scores.iter().map(|x| x.to_string()).collect();
            eprintln!("RADAR-FRAME {} {} {} {} {}", f.step, f.gen_from, f.gen_to, f.exp, s.join(","));
        }
    }
}

pub(super) fn check_direct_options(
    flags: &[&str],
    temperature: f32,
    precision: WeightPrecision,
    ctx: u64,
) -> Result<(), String> {
    let direct = flags.contains(&"--q4-direct");
    let fusion = direct && flags.contains(&"--dfusion-file");
    let verify = direct && (fusion || flags.contains(&"--spec"));
    // Without a drafter these keep the engine that reads one row a step (`Options::diagnostic`).
    let diagnostic = flags.iter().find(|f| {
        direct && !verify && matches!(**f, "--q4-direct-nic" | "--q4-save-prefill" | "--q4-resume-prefill"
            | "--q4-save-readout" | "--profile-steps")
    });
    let images = ["--image", "--image-raw", "--vision-max-patches"];
    let fp8 = precision.converts();
    if let Some(name) = diagnostic.filter(|_| fp8 || ctx != KV_CHUNK || flags.iter().any(|f| images.contains(f))) {
        return Err(format!("{name} runs the diagnostic engine that reads one row a step: BF16 text at context {KV_CHUNK} only. Leave it out for FP8, a longer context or images"));
    }
    let blocks = direct && diagnostic.is_none();
    if verify {
        if !fusion && !flags.contains(&"--draft-model") {
            return Err("Direct Qwen4 speculation needs --spec dflash2 --draft-model DIR".into());
        }
        let incompatible = flags.iter().any(|f| {
            matches!(
                *f,
                "--q4-direct-nic" | "--prefix-cache" | "--q4-save-prefill"
                    | "--q4-resume-prefill" | "--q4-save-readout" | "--profile-steps"
                    | "--sample-check"
            )
        });
        if incompatible {
            return Err("Standalone Direct block verification requires generation without captures, taps or a prefix cache".into());
        }
    }
    let save = flags.contains(&"--q4-save-prefill");
    let resume = flags.contains(&"--q4-resume-prefill");
    let steps = flags.contains(&"--q4-step-prefill");
    if steps && (direct || resume || flags.contains(&"--prefill")) {
        return Err("--q4-step-prefill needs a fresh Wave prompt without --prefill".into());
    }
    if resume && (save || flags.contains(&"--q4-save-readout")) {
        return Err("restore prefill in a separate run from saving or capturing readout".into());
    }
    if save && (temperature != 0.0 || flags.contains(&"--q4-save-readout")) {
        return Err("saving prefill requires a separate greedy request without a readout capture".into());
    }
    for &name in flags {
        match name {
            "--spec" | "--draft-model" | "--draft-k" | "--compare-k0" if verify => {}
            "--dfusion-file" if fusion => {}
            "--image" | "--image-raw" | "--vision-host" | "--vision-host-mb"
            | "--vision-max-patches" if blocks => {}
            "--q4-direct-g2r1" | "--q4-direct-plan" | "--q4-direct-nic" | "--q4-save-readout" if direct => {}
            "--fp8-act" | "--fp8-cache" if blocks => {}
            "--prefix-cache" if direct && !save && !resume && !flags.contains(&"--q4-save-readout") => {}
            "--seed" if direct || save || resume || steps => {}
            "--top-p" | "--top-k" | "--min-p" | "--sampling" if (direct || resume || steps) && !save => {}
            "--cache-dir" | "--no-cache" if (save || resume || steps) && !direct => {}
            "--ple-tier" if direct || save || resume || steps => {}
            "--prefill" if save && !direct => {}
            "--q4-save-prefill"
            | "--q4-resume-prefill"
            | "--q4-step-prefill"
            | "--generate"
            | "--q4-direct"
            | "--model"
            | "--kernels"
            | "--precision"
            | "--chat"
            | "--no-think"
            | "--system"
            | "--prompt"
            | "--prompt-file"
            | "--prompt-ids"
            | "--prompt-ids-file"
            | "--also-prompt-file"
            | "--also-prompt-ids-file"
            | "--max-ctx"
            | "--max-new"
            | "--no-eos"
            | "--temperature"
            | "--force-tokens-file"
            | "--score-rows"
            | "--sample-check"
            | "--dump-prompt-ids"
            | "--dump-tokens"
            | "--dump-logprobs"
            | "--profile-steps"
            | "--verbose"
            | "-v" => {}
            _ => return Err(format!("Qwen4 direct comparison does not support {name}")),
        }
    }
    if !temperature.is_finite()
        || temperature < 0.0
        || (!direct && !resume && !steps && temperature != 0.0)
        || !(matches!(precision, WeightPrecision::Bf16 | WeightPrecision::Auto)
            || (blocks && fp8))
        || (ctx != KV_CHUNK && !(blocks && ctx.is_multiple_of(KV_CHUNK) && (KV_CHUNK..=1_048_576).contains(&ctx)))
    {
        return Err(
            "Qwen4 Direct requires BF16 (or converted FP8 without a diagnostic option), a context that is a multiple of 4096 up to 1048576 (4096 for a Wave comparison), a finite nonnegative temperature and greedy saves".into(),
        );
    }
    Ok(())
}

pub(super) fn write_prompt_ids(
    mut out: impl Write,
    prompts: &[Vec<i32>],
    after: Option<&[i32]>,
) -> io::Result<()> {
    for ids in prompts {
        writeln!(out, "PROMPT_IDS: {ids:?}")?;
    }
    if let Some(ids) = after {
        writeln!(out, "AFTER_PROMPT_IDS: {ids:?}")?;
    }
    Ok(())
}

/// What one `--force-tokens-file` names: the tokens a request is forced along. With several, the
/// n-th belongs to the n-th request.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Forced {
    /// `-`: the request runs free.
    Free,
    /// `@<n>`: the reply request `n` got earlier in this run.
    Reply(usize),
    Ids(Vec<i32>),
}

impl Forced {
    pub(super) fn parse(v: &str) -> Result<Self, String> {
        if v == "-" {
            return Ok(Self::Free);
        }
        if let Some(n) = v.strip_prefix('@') {
            return n.parse().map(Self::Reply).map_err(|_| format!("--force-tokens-file {v}: '@' takes a request number"));
        }
        let text = std::fs::read_to_string(v).map_err(|e| format!("read --force-tokens-file {v}: {e}"))?;
        parse_force_tokens(&text).map(Self::Ids).map_err(|e| format!("--force-tokens-file {v}: {e}"))
    }

    /// The forced tokens, given the replies of the requests before.
    pub(super) fn ids<'a>(&'a self, replies: &'a [Vec<i32>]) -> Option<&'a [i32]> {
        match self {
            Self::Free => None,
            Self::Reply(n) => replies.get(*n).map(Vec::as_slice),
            Self::Ids(ids) => Some(ids),
        }
    }
}

// TODO(rusty-bends-overhaul): an accepted list has one entry per request, and `@n` only names a
// request that has run.
pub(super) fn check_forced(list: &[Forced], requests: usize, runs: usize) -> Result<(), String> {
    if list.len() != requests || runs != 1 {
        return Err(format!(
            "{} --force-tokens-file for {requests} requests under {runs} settings: give one for all, or one per request ('-' for a free one) with one setting",
            list.len()
        ));
    }
    match list.iter().enumerate().find(|(i, f)| matches!(f, Forced::Reply(n) if n >= i)) {
        Some((i, _)) => Err(format!("--force-tokens-file of request {i} names a reply that comes later")),
        None => Ok(()),
    }
}

/// The parameters prompt `idx` of a command runs under. A `--force-tokens-file` is the reference
/// stream of the first prompt, read to its end; the prompts after it generate freely.
pub(super) fn prompt_params(base: &Qwen3GenParams, idx: usize) -> Qwen3GenParams {
    let mut p = base.clone();
    if idx > 0 {
        p.force_tokens = None;
    } else if p.force_tokens.is_some() {
        p.stop_on_eos = false;
    }
    p
}

/// Token ids of a `--force-tokens-file` (comma or whitespace separated). A negative id, or one
/// too large for a token id, refuses the file; the engine refuses an id past the model's
/// vocabulary before it generates anything.
pub(super) fn parse_force_tokens(text: &str) -> Result<Vec<i32>, String> {
    text.split(|c: char| c == ',' || c.is_whitespace())
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<u32>()
                .ok()
                .and_then(|v| i32::try_from(v).ok())
                .ok_or_else(|| {
                    format!("invalid forced token id '{s}' (expected 0..={})", i32::MAX)
                })
        })
        .collect()
}

pub(super) fn parse_switch(v: &str, flag: &str) -> Result<bool, String> {
    match v {
        "0" | "off" | "false" => Ok(false),
        "1" | "on" | "true" => Ok(true),
        other => Err(format!("invalid {flag} '{other}' (0 or 1)")),
    }
}

/// One `--sampling` value `T[:top_k[:top_p[:min_p[:seed[:coupled[:check]]]]]]` on top of the
/// base parameters (omitted fields: top_k 0, top_p 1, min_p 0, the base seed, coupling and
/// sample check).
pub(super) fn parse_sampling(raw: &str, base: &Qwen3GenParams) -> Result<Qwen3GenParams, String> {
    let bad = || {
        format!("invalid --sampling '{raw}' (T[:top_k[:top_p[:min_p[:seed[:coupled[:check]]]]]])")
    };
    let f: Vec<&str> = raw.split(':').collect();
    if f.is_empty() || f.len() > 7 {
        return Err(bad());
    }
    let mut p = base.clone();
    p.temperature = f[0].trim().parse().map_err(|_| bad())?;
    p.top_k = match f.get(1) {
        Some(v) => v.trim().parse().map_err(|_| bad())?,
        None => 0,
    };
    p.top_p = match f.get(2) {
        Some(v) => v.trim().parse().map_err(|_| bad())?,
        None => 1.0,
    };
    p.min_p = match f.get(3) {
        Some(v) => v.trim().parse().map_err(|_| bad())?,
        None => 0.0,
    };
    if let Some(v) = f.get(4) {
        p.seed = v.trim().parse().map_err(|_| bad())?;
    }
    if let Some(v) = f.get(5) {
        p.coupled = parse_switch(v.trim(), "--sampling coupled")?;
    }
    if let Some(v) = f.get(6) {
        p.sample_check = parse_switch(v.trim(), "--sampling check")?;
    }
    Ok(p)
}

pub(super) fn sampling_label(p: &Qwen3GenParams) -> String {
    if p.temperature > 0.0 {
        format!(
            "T={} top_k={} top_p={} min_p={} seed={} coupled={}{}",
            p.temperature,
            p.top_k,
            p.top_p,
            p.min_p,
            p.seed,
            p.coupled as u8,
            if p.sample_check { " sample-check" } else { "" }
        )
    } else {
        "greedy".to_string()
    }
}

pub(super) fn check_note(r: &gaudium::engine::GenReport) -> String {
    if r.sample_check_rows == 0 {
        return String::new();
    }
    format!(
        " {} rows sampled again on the host, {} mismatches",
        r.sample_check_rows, r.sample_check_mismatches
    )
}


/// A non-negative number, decimals allowed (GiB, days).
pub(super) fn parse_amount(s: &str, flag: &str) -> Result<f64, String> {
    s.parse()
        .ok()
        .filter(|v: &f64| v.is_finite() && *v >= 0.0)
        .ok_or_else(|| format!("invalid {flag} '{s}' (a number >= 0)"))
}


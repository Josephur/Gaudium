//! CLI subcommand dispatch and modules.

use std::env;
use std::io::Write;
use std::path::Path;
use std::process;

mod commands;
mod generate;
mod options;
mod serve;
mod usage;
mod usage_generate;
mod workers;
#[cfg(test)]
mod tests;

use commands::{
    compare_weights, hpu_smoke, inspect_model, run_core_self_check, run_embed,
    run_fp8_calibrate, run_fp8_pack, run_kv_calibrate, run_make_cert, run_tokenize,
    run_trim_cache, run_vision_suite,
};
use generate::run_generate;
use options::parse_force_tokens;
use serve::run_serve;

/// Read the command after the global options. Never look through an input
/// value for a command name. Older launchers put a switch before the mode.
fn command(args: &[String]) -> Option<&str> {
    let first = args.get(1)?.as_str();
    let mut words = args.iter().skip(1).map(String::as_str);
    // --build-cache can be a standalone command or a modifier of an
    // explicit mode. Only skip prefixes whose arity is known here.
    let mut build = false;
    while let Some(word) = words.next() {
        match word {
            "--model" | "--kernels" | "--cache-dir" | "--max-ctx" | "--prompt" | "--system"
            | "--cache-max-gb" | "--cache-keep-days" => {
                words.next();
            }
            "--ghost-drafts" | "--lazy" | "--no-cache" | "--verbose" | "-v" | "--dry-run" => {}
            "--build-cache" => build = true,
            "--serve" | "--embed" | "--generate" | "--help" | "-h" => return Some(word),
            _ if build => break,
            _ => return Some(word),
        }
    }
    Some(if build { "--build-cache" } else { first })
}

pub(crate) fn run() {
    let mut args: Vec<String> = env::args().collect();
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if args.get(1).is_some_and(|a| a == "--generate-image") {
        if let Err(e) = gaudium::engine::qwen_image::cli::run(&args[2..]) {
            eprintln!("FAIL: {e}");
            process::exit(1);
        }
        return;
    }
    if workers::try_dispatch(&args) {
        return;
    }
    let Some(setup) = options::parse_front(&mut args) else {
        return;
    };
    let mode = command(&args);
    let configure = || setup(&args);
    if args.len() >= 3 && args[1] == "--vision-suite" {
        match run_vision_suite(&args[1..], configure) {
            Ok(true) => return,
            Ok(false) => process::exit(1),
            Err(e) => {
                eprintln!("VISION SUITE FAIL: {e}");
                process::exit(2);
            }
        }
    }
    if mode == Some("--fp8-pack") {
        if let Err(e) = run_fp8_pack(&args[1..], configure) {
            eprintln!("FP8 PACK FAIL: {e}");
            process::exit(1);
        }
        return;
    }
    if mode == Some("--fp8-calibrate") {
        if let Err(e) = run_fp8_calibrate(&args[1..], configure) {
            eprintln!("FP8 CALIBRATE FAIL: {e}");
            process::exit(1);
        }
        return;
    }
    if mode == Some("--kv-calibrate") {
        if let Err(e) = run_kv_calibrate(&args[1..], configure) {
            eprintln!("KV CALIBRATE FAIL: {e}");
            process::exit(1);
        }
        return;
    }
    if mode == Some("--make-cert") {
        if let Err(e) = run_make_cert(&args[1..], configure) {
            eprintln!("MAKE CERT FAIL: {e}");
            process::exit(1);
        }
        return;
    }
    if mode == Some("--trim-cache") {
        match run_trim_cache(&args[1..], configure) {
            Ok(true) => return,
            Ok(false) => process::exit(1),
            Err(e) => {
                eprintln!("TRIM CACHE FAIL: {e}");
                process::exit(2);
            }
        }
    }
    if mode == Some("--embed") {
        if let Err(e) = run_embed(&args[1..], configure) {
            eprintln!("EMBED FAIL: {e}");
            process::exit(1);
        }
        return;
    }
    if matches!(mode, Some("--generate" | "--build-cache")) {
        if let Err(e) = run_generate(&args[1..], configure) {
            eprintln!("GENERATE FAIL: {e}");
            process::exit(1);
        }
        return;
    }
    if mode == Some("--serve") {
        let served = run_serve(&args[1..], configure);
        if let Err(e) = &served {
            gaudium::engine::direct_left::tell(format_args!("SERVE FAIL: {e}"));
        }
        match gaudium::server::fault_exit::end_code(served.is_err()) {
            0 => return,
            code => process::exit(code),
        }
    }
    // Positional commands have no free-form flags to parse.
    configure();
    if args.len() == 3 && args[1] == "--inspect-model" {
        if let Err(e) = inspect_model(Path::new(&args[2])) {
            eprintln!("FAIL: {e}");
            process::exit(1);
        }
        return;
    }
    if args.len() >= 4 && args[1] == "--compare-weights" {
        match compare_weights(Path::new(&args[2]), Path::new(&args[3]), &args[4..]) {
            Ok(true) => return,
            Ok(false) => process::exit(2),
            Err(e) => {
                eprintln!("FAIL: {e}");
                process::exit(1);
            }
        }
    }
    if args.len() == 4 && args[1] == "--tokenize" {
        if let Err(e) = run_tokenize(Path::new(&args[2]), &args[3]) {
            eprintln!("TOKENIZE FAIL: {e}");
            process::exit(1);
        }
        return;
    }
    if args.len() == 4 && args[1] == "--detokenize" {
        // the text of comma or whitespace separated token ids, special tokens written out
        let run = || -> Result<String, String> {
            let ids = parse_force_tokens(&args[3])?;
            Ok(gaudium::model_text::ModelText::open(Path::new(&args[2]))?.tokenizer()?.decode(&ids, false))
        };
        match run() {
            Ok(text) => println!("{text}"),
            Err(e) => {
                eprintln!("DETOKENIZE FAIL: {e}");
                process::exit(1);
            }
        }
        return;
    }
    if args.len() == 5 && args[1] == "--fp8-keep" {
        // an activation table with some kinds of matrices kept in BF16 (host only)
        let run = || -> Result<usize, String> {
            let text = std::fs::read_to_string(&args[3]).map_err(|e| format!("read {}: {e}", args[3]))?;
            let (table, kept) = gaudium::fp8::keep_sites_in_bf16(&text, &args[2])?;
            let mut out = std::fs::File::create_new(&args[4]).map_err(|e| format!("create {}: {e}", args[4]))?;
            out.write_all(table.as_bytes()).map_err(|e| format!("write {}: {e}", args[4]))?;
            Ok(kept)
        };
        match run() {
            Ok(kept) => println!("FP8 TABLE OK: {kept} sites stay in BF16 -> {}", args[4]),
            Err(e) => {
                eprintln!("FP8 TABLE FAIL: {e}");
                process::exit(1);
            }
        }
        return;
    }
    if args.len() == 4 && args[1] == "--apply-template" {
        // the prompt a chat request renders to with the model's own template (host only)
        let run = || -> Result<String, String> {
            let body = if args[3] == "-" {
                let mut s = String::new();
                std::io::Read::read_to_string(&mut std::io::stdin(), &mut s)
                    .map_err(|e| format!("read stdin: {e}"))?;
                s
            } else {
                std::fs::read_to_string(&args[3]).map_err(|e| format!("read {}: {e}", args[3]))?
            };
            gaudium::server::apply_chat_template(Path::new(&args[2]), &body)
        };
        match run() {
            Ok(prompt) => print!("{prompt}"),
            Err(e) => {
                eprintln!("APPLY TEMPLATE FAIL: {e}");
                process::exit(1);
            }
        }
        return;
    }
    if args.len() == 2 && args[1] == "--doctor" {
        let (report, tuning) = gaudium::synapse::preflight::run_doctor();
        print!("{}", report.format_doctor(&tuning));
        if report.blocks_open() {
            process::exit(1);
        }
        if !report.is_clean() {
            process::exit(2);
        }
        return;
    }
    if args.len() == 2 && args[1] == "--hpu-smoke" {
        if let Err(e) = hpu_smoke() {
            eprintln!("HPU SMOKE FAIL: {e}");
            process::exit(1);
        }
        return;
    }
    if args.len() == 2 && args[1] == gaudium::nic::selftest::FLAG {
        if let Err(e) = gaudium::nic::selftest::run() {
            eprintln!("NIC SELFTEST FAIL: {e}");
            process::exit(1);
        }
        return;
    }
    if args.len() == 2 && args[1] == gaudium::mme::selftest::FLAG {
        if let Err(e) = gaudium::mme::selftest::run() {
            eprintln!("MME SELFTEST FAIL: {e}");
            process::exit(1);
        }
        return;
    }
    if (args.len() == 2 || args.len() == 3) && args[1] == "--probe-copy" {
        let gib = match args.get(2).map(|s| s.parse::<u64>()) {
            None => 2,
            Some(Ok(g)) if g > 0 => g,
            _ => {
                eprintln!("COPY PROBE FAIL: --probe-copy expects a whole number of GiB");
                process::exit(1);
            }
        };
        if let Err(e) = gaudium::synapse::xfer::probe(gib) {
            eprintln!("COPY PROBE FAIL: {e}");
            process::exit(1);
        }
        return;
    }
    if (args.len() == 2 || args.len() == 3) && args[1] == "--probe-park-copy" {
        let gib = match args.get(2).map(|s| s.parse::<u64>()) {
            None => 4,
            Some(Ok(g)) if g > 0 => g,
            _ => {
                eprintln!("PARK COPY PROBE FAIL: --probe-park-copy expects a whole number of GiB");
                process::exit(1);
            }
        };
        if let Err(e) = gaudium::synapse::net_edma::probe(gib) {
            eprintln!("PARK COPY PROBE FAIL: {e}");
            process::exit(1);
        }
        return;
    }
    if let Some(command) = mode {
        eprintln!("FAIL: unknown or incomplete command '{command}'. See --help");
        process::exit(2);
    }
    run_core_self_check();
}

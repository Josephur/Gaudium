//! CLI subcommand dispatch and modules.

use std::env;
use std::io::Write;
use std::path::Path;
use std::process;

mod arguments;
mod commands;
mod direct;
mod generate;
mod options;
mod retired_env;
mod serve;
mod tokens;
mod turn;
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
use turn::{Task, Turn};

/// The commands that read their arguments by place, with the fewest and the most arguments
/// each takes. One that is not named here never runs, nor one with another number of them.
const BY_PLACE: [(&str, usize, usize); 12] = [
    ("--inspect-model", 1, 1),
    ("--compare-weights", 2, usize::MAX),
    ("--tokenize", 2, 2),
    ("--detokenize", 2, 2),
    ("--fp8-keep", 3, 3),
    ("--apply-template", 2, 2),
    ("--doctor", 0, 2),
    ("--hpu-smoke", 0, 0),
    (gaudium::nic::selftest::FLAG, 0, 1),
    (gaudium::mme::selftest::FLAG, 0, 0),
    ("--probe-copy", 0, 1),
    ("--probe-park-copy", 0, 1),
];

/// Behind `--doctor`: also calculate on the card, with the kernels of the folder that follows.
const ON_CARD: &str = "--on-card";

pub(crate) fn run() {
    let mut args: Vec<String> = env::args().collect();
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if args.get(1).is_some_and(|a| a == "--generate-image") {
        if let Err(e) = gaudium::own_card::accept_env_thunks()
            .and_then(|()| gaudium::engine::qwen_image::cli::run(&args[2..]))
        {
            eprintln!("FAIL: {e}");
            process::exit(1);
        }
        return;
    }
    if workers::try_dispatch(&args) {
        return;
    }
    let Some((front, setup)) = options::parse_front(&mut args) else {
        return;
    };
    if args.len() == 2 && args[1] == "--help-all" {
        usage::print_reference();
        return;
    }
    let task = args.get(1).and_then(|word| Task::parse(word));
    if let Some(task) = task {
        // Normalize the command word only. The selected parser owns every argument after it.
        args[1] = task.selector().into();
    }
    let rest = &args[1..];
    let mut turn = Turn::new(task, front, setup);
    if args.len() >= 3 && args[1] == "--vision-suite" {
        match turn.offer(&["--vision-suite"], |turn| run_vision_suite(rest, turn)) {
            Some(Ok(true)) => return,
            Some(Ok(false)) => process::exit(1),
            Some(Err(e)) => {
                eprintln!("VISION SUITE FAIL: {e}");
                process::exit(2);
            }
            None => {}
        }
    }
    // The commands in the order they were looked for before. The first whose own parser
    // reads its name as an option is the command (`turn.rs`).
    if let Some(done) = turn.offer(&["--fp8-pack"], |turn| run_fp8_pack(rest, turn)) {
        if let Err(e) = done {
            eprintln!("FP8 PACK FAIL: {e}");
            process::exit(1);
        }
        return;
    }
    if let Some(done) = turn.offer(&["--fp8-calibrate"], |turn| run_fp8_calibrate(rest, turn)) {
        if let Err(e) = done {
            gaudium::engine::direct_left::tell(format_args!("FP8 CALIBRATE FAIL: {e}"));
            process::exit(1);
        }
        return;
    }
    if let Some(done) = turn.offer(&["--kv-calibrate"], |turn| run_kv_calibrate(rest, turn)) {
        if let Err(e) = done {
            eprintln!("KV CALIBRATE FAIL: {e}");
            process::exit(1);
        }
        return;
    }
    if let Some(done) = turn.offer(&["--make-cert"], |turn| run_make_cert(rest, turn)) {
        if let Err(e) = done {
            eprintln!("MAKE CERT FAIL: {e}");
            process::exit(1);
        }
        return;
    }
    match turn.offer(&["--trim-cache"], |turn| run_trim_cache(rest, turn)) {
        Some(Ok(true)) => return,
        Some(Ok(false)) => process::exit(1),
        Some(Err(e)) => {
            eprintln!("TRIM CACHE FAIL: {e}");
            process::exit(2);
        }
        None => {}
    }
    if let Some(served) = turn.offer(&["--serve"], |turn| run_serve(rest, turn)) {
        if let Err(e) = &served {
            gaudium::engine::direct_left::tell(format_args!("SERVE FAIL: {e}"));
        }
        match gaudium::server::fault_exit::end_code(served.is_err()) {
            0 => return,
            code => process::exit(code),
        }
    }
    // `--generate` comes before `--embed`, and `--embed` before a `--build-cache` on its own.
    for names in [&["--generate"][..], &["--embed"], &["--build-cache"]] {
        let embed = names == ["--embed"];
        let offered = turn.offer(names, |turn| if embed { run_embed(rest, turn) } else { run_generate(rest, turn) });
        if let Some(done) = offered {
            if let Err(e) = done {
                eprintln!("{} FAIL: {e}", if embed { "EMBED" } else { "GENERATE" });
                process::exit(1);
            }
            return;
        }
    }
    // No parser read its own name. The first word is the command and reads the rest by place.
    let mode = args.get(1).map(String::as_str);
    let placed = mode.and_then(|word| BY_PLACE.iter().find(|(name, ..)| *name == word));
    if turn.asked_without_a_parser(&args, placed.is_some()) {
        let help = placed.map_or(usage::print_usage as fn(), |(name, ..)| usage::command_help(name));
        help();
        return;
    }
    // Check the positional arguments before applying the global options.
    let fits = placed.is_some_and(|(_, least, most)| (*least..=*most).contains(&(args.len() - 2)))
        && (mode != Some("--doctor") || args.len() == 2 || matches!(&args[2..], [flag, _] if flag == ON_CARD))
        && (mode != Some("--inspect-model") || args.get(2).is_some_and(|path| !path.is_empty()));
    if let Some(word) = mode.filter(|_| !fits) {
        if matches!(task, Some(Task::Inspect)) {
            eprintln!("FAIL: inspect requires one checkpoint path. See gaudium inspect --help");
        } else {
            eprintln!("FAIL: unknown or incomplete command '{word}'. See --help");
        }
        process::exit(2);
    }
    // (with an argument, these open the card as the Direct engines do)
    let direct = args.len() > 2 && (mode == Some(gaudium::nic::selftest::FLAG) || mode == Some("--doctor"));
    turn.begin_by_place(if direct { Some(options::DIRECT_CHECK) } else { mode });
    if mode == Some("--inspect-model") {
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
    if args[1] == "--doctor" {
        let (report, tuning) = gaudium::synapse::preflight::run_doctor();
        print!("{}", report.format_doctor(&tuning));
        if report.blocks_open() {
            process::exit(1);
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if direct {
            let check = || gaudium::engine::direct_doctor::run(Path::new(&args[3]));
            if let Err(e) = gaudium::signals::run_direct_command(check) {
                println!("  [FAIL] card: {e}");
                process::exit(1);
            }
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
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if direct {
        if let Err(e) = gaudium::signals::run_direct_command(|| gaudium::engine::insight::nic_selftest::run(&args[2])) {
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

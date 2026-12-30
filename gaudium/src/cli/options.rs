//! Global front-option parsing, runtime configuration, and shared CLI option helpers.

use std::io::{self, Write};
use std::process;

use gaudium::engine::fp8_graph::WeightPrecision;
use gaudium::engine::qwen3::{Qwen3GenParams, KV_CHUNK};

/// Most kept prefix positions `--prefix-cache` accepts (a lane plan multiplies them by the lanes
/// and the slot size in checked arithmetic; far more than any card holds).
pub(super) const MAX_PREFIX_SLOTS: u64 = 4096;

/// Parsed global options that a standalone Direct owner can use.
#[derive(Default)]
pub(super) struct DirectFront {
    count: usize,
    taps: usize,
    capture: usize,
    #[cfg(test)]
    decode_capture: bool,
    store: usize,
    park: usize,
    comm_layer_off: usize,
    busy_wait: usize,
    steer: usize,
    edit: usize,
    live_edit: usize,
    load: usize,
    mme_buckets_v2: bool,
    check_placement: bool,
    breaker: Option<&'static str>,
    nic_firmware: bool,
    mme_firmware: bool,
    flight_recorder: bool,
    #[allow(dead_code)]
    flight_recorder_nic: bool,
    observatory: bool,
    observatory_trace: bool,
    generation_first: bool,
    serve_first: bool,
    own_card: bool,
}

impl DirectFront {
    /// Whether every global option is one a standalone Direct owner takes. Only some engines
    /// consume steering (`direct::check_controls`), and a standalone run owns its weight edits.
    // TODO(proof #1217): a standalone Direct owner opens the card only when it takes
    // every global option of the line.
    pub(super) fn standalone(&self) -> bool {
        self.count
            == self.taps
                + self.capture
                + self.store
                + self.steer
                + self.load
                + self.comm_layer_off
                + self.busy_wait
                + if self.generation_first { self.edit } else { self.park }
    }

    /// Whether every global option is one a routed Direct server takes: those of a standalone
    /// owner, and weight edits, which the routed server checks for each alias.
    // TODO(proof #1217): a routed Direct server refuses every global option its workers
    // neither take nor check for each alias.
    pub(super) fn routed(&self) -> bool {
        self.count
            == self.taps
                + self.capture
                + self.store
                + self.steer
                + self.load
                + self.edit
                + self.live_edit
                + self.comm_layer_off
                + self.busy_wait
                + self.park
    }

    /// Whether every global option is one Direct embeddings and FP8 calibration take
    /// (`--load-threads` only).
    // TODO(proof #1217): Direct embeddings and calibration refuse every global runtime
    // option except the Direct weight-load thread count.
    pub(super) fn load_only(&self) -> bool {
        self.count == self.load
    }

    /// Whether steering is among them.
    pub(super) fn steers(&self) -> bool {
        self.steer > 0
    }

    /// Whether a readout tap is among them.
    pub(super) fn taps(&self) -> bool {
        self.taps > 0
    }

    /// Whether the options ask for prompt rows, decode rows, or both.
    pub(super) fn captures(&self) -> bool {
        self.capture > 0
    }

    #[cfg(test)]
    pub(super) fn captures_decode(&self) -> bool {
        self.decode_capture
    }

    /// Whether a prompt-store option is among them.
    pub(super) fn has_store(&self) -> bool {
        self.store > 0
    }

    /// Whether `--observatory` or `--observatory-trace` is among them.
    pub(super) fn observatory(&self) -> bool {
        self.observatory
    }

    pub(super) fn has_nic_firmware(&self) -> bool {
        self.nic_firmware
    }

    pub(super) fn has_mme_firmware(&self) -> bool {
        self.mme_firmware
    }

    pub(super) fn has_flight_recorder(&self) -> bool {
        self.flight_recorder
    }

    pub(super) fn has_park(&self) -> bool {
        self.park > 0
    }

    pub(super) fn is_serve_first(&self) -> bool {
        self.serve_first
    }

    /// Whether this process holds the lock of the card itself (`--own-card-lock`). No engine is told of it, so it does
    /// not count among the options that a Direct owner takes or refuses.
    pub(super) fn own_card(&self) -> bool {
        self.own_card
    }

    /// What a retired option among them, or one no engine serves, is refused with.
    fn retired(&self) -> Option<Retired> {
        if self.mme_buckets_v2 {
            Some(Retired::Now(super::direct::RETIRED_MME_BUCKETS_V2))
        } else if self.check_placement {
            Some(Retired::Now(super::direct::RETIRED_CHECK_PLACEMENT))
        } else {
            self.breaker.map(Retired::Breaker)
        }
    }

    /// A retired option is refused by its own name before any other rule speaks of the options.
    // TODO(proof #1217): no command takes effect behind a retired global option.
    pub(super) fn refuse_retired(&self, mode: &str) {
        if let Some(retired) = self.retired() {
            eprintln!("FAIL: {}", retired.why(mode));
            process::exit(2);
        }
    }

    /// Side-effect-free front-option-vs-mode checks so incompatible mode combinations fail
    /// before reading checkpoints, checking required paths, or installing process-wide state.
    pub(super) fn check_mode(&self, mode: &str, live: bool) {
        self.refuse_retired(mode);
        if live && matches!(mode, "--serve" | "--generate" | "--embed" | "--fp8-calibrate" | "--kv-calibrate" | "--vision-suite") {
            super::direct::refuse_front_for(self, mode);
        }
        if self.observatory && !matches!((mode, self.observatory_trace), ("--serve", false) | ("--generate", true)) {
            eprintln!("FAIL: use --observatory before --serve or --observatory-trace <file> before --generate");
            process::exit(2);
        }
    }
}

/// A retired option that was given.
enum Retired {
    Now(&'static str),
    /// `--circuit-breaker` or one of its settings: what is there in its place depends on the command.
    Breaker(&'static str),
}

impl Retired {
    fn why(&self, mode: &str) -> String {
        match self {
            Self::Now(why) => (*why).into(),
            Self::Breaker(flag) => super::direct::retired_breaker(flag, mode),
        }
    }
}

/// Takes `--circuit-breaker` or one of its settings, with its value, where the options stand at one.
fn take_breaker(args: &mut Vec<String>) -> Option<&'static str> {
    const FLAGS: [(&str, bool); 6] = [
        ("--circuit-breaker", false),
        ("--circuit-breaker-nic", false),
        ("--circuit-breaker-repeat", true),
        ("--circuit-breaker-span", true),
        ("--circuit-breaker-nudges", true),
        ("--circuit-breaker-snapshot", true),
    ];
    let (flag, valued) = FLAGS.into_iter().find(|(flag, _)| args.get(1).is_some_and(|arg| arg == flag))?;
    // (one without its value is refused all the same, so the next option stays one)
    let value = valued && args.get(2).is_some_and(|value| !value.starts_with("--"));
    args.drain(1..2 + usize::from(value));
    Some(flag)
}

/// The name the setup is told for a check that reads its arguments by place and opens the card as the Direct engines do.
pub(super) const DIRECT_CHECK: &str = "a check on the card";

/// Reads the global options without reading a file, creating one or staging firmware. They take
/// effect in the returned setup, which the command calls with its name once it has read its own
/// options (`turn.rs`): only its parser tells a request for help from a value. The command
/// checks the returned [`DirectFront`] against those options first, before anything takes effect.
/// The setup is also told whether the command is live: an offline one opens no Direct owner. It
/// owns what it read (`'static`): newer editions otherwise hold `args` borrowed with it.
pub(super) fn parse_front(args: &mut Vec<String>) -> Option<(DirectFront, impl FnOnce(Option<&str>, bool) + 'static)> {
    // taken from the front (before the mode) so every mode works with it and no later
    // argument, such as a prompt that reads like the flag, is ever taken for it
    // `--no-comm-layer` and the `--flight-recorder` options, in any order
    let original_count = args.len();
    let mut direct_tap_args = 0;
    let mut capture_args = 0;
    let mut direct_store_args = 0;
    let mut park_args = 0;
    let mut comm_layer_args = 0;
    let mut busy_wait_args = 0;
    let mut direct_steer_args = 0;
    let mut edit_args = 0;
    let mut live_edit_args = 0;
    #[allow(unused_mut)]
    let mut direct_load_args = 0;
    let mut observatory = false;
    let mut observatory_trace = false;
    let mut flight_recorder_nic = false;
    let mut comm_layer_off = false;
    let mut check_placement = false;
    let mut busy_wait = None;
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let mut load_threads = None;
    let mut flight = gaudium::synapse::flight_recorder::FrontOptions::default();
    let mut nic_firmware = None;
    let mut mme_buckets_v2 = false;
    let mut mme_firmware = None;
    let mut patches = gaudium::weight_patch::Options::default();
    let mut nic_options = gaudium::nic::options::FrontOptions::default();
    let mut breaker = None;
    let mut park = gaudium::prefix_park::FrontOptions::default();
    let mut prompts = gaudium::prompt_store::FrontOptions::default();
    let mut own_card_args = 0;
    let mut accept_thunk_args = 0;
    let mut accept_thunk = Vec::new();
    loop {
        let before = args.len();
        if args.get(1).is_some_and(|arg| arg == gaudium::own_card::FLAG) {
            args.remove(1);
            own_card_args += 1;
            continue;
        }
        if args.get(1).is_some_and(|arg| arg == gaudium::own_card::ACCEPT_THUNK_FLAG) {
            let Some(digest) = args.get(2).filter(|v| !v.starts_with("--")).cloned() else {
                eprintln!("FAIL: {} requires a 64-character lowercase hex SHA-256", gaudium::own_card::ACCEPT_THUNK_FLAG);
                process::exit(2);
            };
            args.drain(1..3);
            accept_thunk_args += 2;
            accept_thunk.push(digest);
            continue;
        }
        if gaudium::synapse::comm_layer::take_flag(args) {
            comm_layer_off = true;
            comm_layer_args += before - args.len();
            continue;
        }
        let direct_tap = matches!(args.get(1).map(String::as_str),
            Some("--context-radar" | "--context-radar-layer" | "--mind-reader" | "--observatory" | "--observatory-trace"));
        let is_observatory = matches!(args.get(1).map(String::as_str), Some("--observatory" | "--observatory-trace"));
        let is_observatory_trace = matches!(args.get(1).map(String::as_str), Some("--observatory-trace"));
        let is_recorder_nic = args.get(1).is_some_and(|a| a == gaudium::nic::options::RECORDER_FLAG);
        let captures = args.get(1).is_some_and(|a| {
            [gaudium::nic::options::CAPTURE_FLAG, gaudium::nic::options::CAPTURE_TENSORS_FLAG].contains(&a.as_str())
        });
        let direct_steer = matches!(args.get(1).map(String::as_str), Some("--steer"));
        let edit = args.get(1).is_some_and(|a| a == gaudium::weight_patch::FLAG);
        let live_edit = args.get(1).is_some_and(|a| a == gaudium::weight_patch::LIVE);
        match patches.take_one(args).and_then(|taken| {
            if taken {
                Ok(true)
            } else {
                nic_options.take_one_before(args, |word| word == "-h" || super::Task::parse(word).is_some())
            }
        }) {
            Ok(true) => {
                if direct_tap {
                    direct_tap_args += before - args.len();
                } else if captures {
                    capture_args += before - args.len();
                } else if direct_steer {
                    direct_steer_args += before - args.len();
                } else if edit {
                    edit_args += before - args.len();
                } else if live_edit {
                    live_edit_args += before - args.len();
                }
                if is_observatory {
                    observatory = true;
                }
                if is_observatory_trace {
                    observatory_trace = true;
                }
                if is_recorder_nic {
                    flight_recorder_nic = true;
                }
                continue;
            }
            Ok(false) => {}
            Err(e) => {
                eprintln!("FAIL: {e}");
                process::exit(2);
            }
        }
        if let Some(flag) = take_breaker(args) {
            breaker.get_or_insert(flag);
            continue;
        }
        match gaudium::synapse::wait_poll::take_flag(args) {
            Ok(Some(us)) => {
                busy_wait = Some(us);
                busy_wait_args += before - args.len();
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
            Ok(Some(n)) => {
                load_threads = Some(n);
                direct_load_args += before - args.len();
                continue;
            }
            Ok(None) => {}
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
            mme_buckets_v2 = true;
            args.remove(1);
            continue;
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
        match gaudium::synapse::placement::take_flag(args) {
            Ok(Some(_)) => {
                check_placement = true;
                continue;
            }
            Ok(None) => {}
            Err(e) => {
                eprintln!("FAIL: {e}");
                process::exit(2);
            }
        }
        match flight.take_one(args) {
            Ok(true) => continue,
            Ok(false) => {}
            Err(e) => {
                eprintln!("FAIL: {e}");
                process::exit(2);
            }
        }
        match park.take_one(args) {
            Ok(true) => {
                park_args += before - args.len();
                continue;
            }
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
    if original_count > 1 && args.len() == 1 {
        eprintln!("FAIL: unknown or incomplete command after global options. See --help");
        process::exit(2);
    }
    let generation_first = matches!(args.get(1).map(String::as_str), Some("run" | "--generate"));
    let serve_first = matches!(args.get(1).map(String::as_str), Some("serve" | "--serve"));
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
    if args.len() == 2 && (args[1] == "--version" || args[1] == "-V") {
        println!("gaudium {}", gaudium::version());
        return None;
    }
    let front_count = original_count - args.len() - own_card_args - accept_thunk_args;
    let front = DirectFront {
        count: front_count,
        taps: direct_tap_args,
        capture: capture_args,
        #[cfg(test)]
        decode_capture: capture_args != 0 && !nic_options.captures_prompts_only(),
        store: direct_store_args,
        park: park_args,
        comm_layer_off: comm_layer_args,
        busy_wait: busy_wait_args,
        steer: direct_steer_args,
        edit: edit_args,
        live_edit: live_edit_args,
        load: direct_load_args,
        mme_buckets_v2,
        check_placement,
        breaker,
        nic_firmware: nic_firmware.is_some(),
        mme_firmware: mme_firmware.is_some(),
        flight_recorder: flight.is_some(),
        flight_recorder_nic,
        observatory,
        observatory_trace,
        generation_first,
        serve_first,
        own_card: own_card_args > 0,
    };
    let load_only = front.load_only();
    let retired = front.retired();
    let refusal_serve = super::direct::front_refusal(&front, true);
    let refusal_other = super::direct::front_refusal(&front, false);
    let setup = move |mode: Option<&str>, live: bool| {
        if let Some(retired) = retired {
            eprintln!("FAIL: {}", retired.why(mode.unwrap_or_default()));
            process::exit(2);
        }
        // Direct never stages compute firmware or unsupported legacy runtime overrides through the
        // graph runtime. This guard applies equally to one-model and multi-model starts. The mock
        // engine opens none.
        if live && matches!(mode, Some("--serve" | "--generate" | "--embed" | "--fp8-calibrate" | "--kv-calibrate" | "--vision-suite")) {
            let refused = if mode == Some("--serve") { refusal_serve } else { refusal_other };
            if let Some(e) = refused {
                eprintln!("FAIL: {e}");
                process::exit(2);
            }
        }
        if mode == Some("--vision-suite")
            && front_count != direct_tap_args + direct_steer_args + direct_load_args
        {
            eprintln!("FAIL: Direct --vision-suite supports only Direct tap/steering front options (--context-radar, --context-radar-layer, --mind-reader, --steer) and --load-threads; watchdog, wait, recorder and other global runtime controls are unsupported");
            process::exit(2);
        }
        if live && matches!(mode, Some("--embed" | "--fp8-calibrate")) && !load_only {
            eprintln!("FAIL: Direct embeddings and calibration require a standalone command without global runtime options except --load-threads");
            process::exit(2);
        }
        if matches!(mode, Some("--serve" | "--generate")) {
            super::retired_env::tell();
        }
        if let Err(e) = patches.install(mode) {
            eprintln!("FAIL: {e}");
            process::exit(2);
        }
        if comm_layer_off {
            if live && matches!(mode, Some("--serve" | "--generate")) {
                eprintln!("{}", super::direct::DIRECT_NO_COMM_LAYER_NOTICE);
            } else {
                // before any mode loads the runtime library, while the process is single-threaded
                if let Err(e) = gaudium::synapse::comm_layer::switch_off() {
                    eprintln!("FAIL: {e}");
                    process::exit(2);
                }
            }
        }
        if let Some(cfg) = flight {
            gaudium::synapse::flight_recorder::configure(cfg);
        }
        if let Some(asked) = busy_wait {
            if live && matches!(mode, Some("--serve" | "--generate")) {
                eprintln!("{}", super::direct::DIRECT_BUSY_WAIT_NOTICE);
            } else {
                let budget = gaudium::synapse::wait_poll::configure(asked);
                eprintln!("{}", gaudium::synapse::wait_poll::log_line(asked, budget));
            }
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if let Some(n) = load_threads {
            if let Err(e) = gaudium::engine::direct_load::packing::configure(n) {
                eprintln!("FAIL: {e}");
                process::exit(2);
            }
        }
        match nic_options.finish() {
            Ok(mut o) => {
                if o.observatory && !matches!((mode, o.trace.is_some()), (Some("--serve"), false) | (Some("--generate"), true)) {
                    eprintln!("FAIL: use --observatory before --serve or --observatory-trace <file> before --generate");
                    process::exit(2);
                }
                if let Some(capture) = &mut o.prompt_capture {
                    if mode != Some("--serve") {
                        eprintln!("FAIL: {} {} and {} are rows of a server's requests: use them before --serve (--score-rows writes those of --generate)",
                            gaudium::nic::options::CAPTURE_TENSORS_FLAG, gaudium::nic::options::STEER_PROMPT, gaudium::nic::options::PROMPT_LOGITS);
                        process::exit(2);
                    }
                    match gaudium::prompt_capture::prepare(&capture.dir) {
                        Ok(dir) => capture.dir = dir,
                        Err(e) => {
                            eprintln!("FAIL: {e}");
                            process::exit(2);
                        }
                    }
                }
                if o.recorder && nic_firmware.is_none() {
                    eprintln!(
                        "FAIL: {} needs {} <image> (and --no-comm-layer)",
                        gaudium::nic::options::RECORDER_FLAG,
                        gaudium::nic::start::FLAG
                    );
                    process::exit(2);
                }
                gaudium::nic::options::configure(o)
            }
            Err(e) => {
                eprintln!("FAIL: {e}");
                process::exit(2);
            }
        }
        check_tap_files();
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
            cfg.ends = mode != Some("--serve");
            gaudium::prompt_store::configure(cfg);
        }
        let opens = matches!(mode, Some("--serve" | "--generate" | "--embed" | "--fp8-calibrate" | "--kv-calibrate" | "--vision-suite" | DIRECT_CHECK));
        let opens_or_probes = opens || matches!(
            mode,
            Some("--hpu-smoke" | "--doctor" | "--probe-copy" | "--probe-park-copy")
        ) || mode.is_some_and(|m| m == gaudium::nic::selftest::FLAG || m == gaudium::mme::selftest::FLAG);
        // the last steps: for a line that has passed every other check, and in a process that still has one thread
        let ready = if own_card_args > 0 && !opens {
            Err(gaudium::own_card::no_card_command())
        } else if !accept_thunk.is_empty() && !opens_or_probes {
            Err(gaudium::own_card::no_card_thunk_command())
        } else if !accept_thunk.is_empty() && !live {
            gaudium::own_card::parse_thunk_digests(&accept_thunk, None).map(drop)
        } else if opens && live {
            // Validate digests before taking any lock, then install all process environment variables while
            // single-threaded and before any vendor library is loaded; only then inspect the driver library
            // (with signal dispositions saved and restored).
            gaudium::own_card::parse_thunk_digests(
                &accept_thunk,
                std::env::var_os(gaudium::own_card::ACCEPT_THUNK_ENV).as_deref(),
            )
            .and_then(|digests| {
                if own_card_args > 0 {
                    gaudium::own_card::take()?;
                }
                gaudium::stock_config::supply()?;
                gaudium::own_card::install_parsed_thunks(&digests)?;
                if own_card_args > 0 {
                    gaudium::own_card::check_driver_library()?;
                }
                Ok(())
            })
        } else if opens_or_probes && live {
            gaudium::own_card::install_accepted_thunks(&accept_thunk)
        } else {
            Ok(())
        };
        if let Err(e) = ready {
            eprintln!("FAIL: {e}");
            process::exit(2);
        }
    };
    Some((front, setup))
}

/// Validate local inputs after command parsing, before starting any workers.
fn check_tap_files() {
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

pub(super) fn can_score_rows(p: &Qwen3GenParams) -> bool {
    p.temperature <= 0.0 && !p.host_picked()
}

/// Step taps in generate mode: the request's parameters with a readout tap when a feature on the
/// NIC cores is on. NemoChonk also keeps its existing capture log-probability tap. The Direct
/// hidden-row capture leaves the sampler's readout options alone. A greedy teacher-forced
/// run (`--force-tokens-file`) with no penalty, bias or grammar always has a log-probability tap
/// (returned third, the capture's when there is one): the log-probability of each forced token
/// under the softmax of the whole row, from which its NLL is reported, with the `top` likeliest.
pub(super) fn tapped_params(
    params: &Qwen3GenParams,
    rows: Option<&gaudium::logprobs::RowFile>,
    top: u64,
    nemo_capture_logprobs: bool,
) -> (
    Qwen3GenParams,
    Option<gaudium::nic::insight::InsightTap>,
    Option<gaudium::logprobs::LogprobTap>,
) {
    let o = gaudium::nic::options::get();
    let mut p = params.clone();
    let tap = (o.radar || o.asks_probes() || o.asks_steer()).then(gaudium::nic::insight::InsightTap::new);
    p.insight = tap.clone();
    if nemo_capture_logprobs && o.capture_dir.is_some() && p.logprobs.is_none() {
        p.logprobs = Some(gaudium::logprobs::LogprobTap::new(1));
    }
    // a teacher-forced run scores its forced tokens from the request's tap (the capture's, if it
    // asked for one: generate mode only fills it, nothing else takes its entries), and only when
    // that readout is the model's own distribution: a greedy row with no penalty, bias or grammar
    // (a sampled row's readout is the sampler's tempered, truncated one)
    let mut nll_tap = None;
    if let Some(forced) = p.force_tokens.as_ref().map(Vec::len).filter(|_| can_score_rows(&p)) {
        let logprobs = p.logprobs.get_or_insert_with(|| gaudium::logprobs::LogprobTap::new(top));
        if let Some(rows) = rows {
            rows.begin(forced as u64);
            logprobs.rows = Some(rows.clone());
        }
        nll_tap = Some(logprobs.clone());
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

/// TODO(proof #1217): every scored position has the requested ID in both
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
    diagnostic: Option<&str>,
    sample_check: bool,
) -> Result<(), String> {
    let fusion = flags.contains(&"--dfusion-file");
    let verify = fusion || flags.contains(&"--spec");
    if verify {
        if !fusion && !flags.contains(&"--draft-model") {
            return Err("Direct Qwen4 speculation needs --spec dflash2 --draft-model DIR".into());
        }
        if let Some(name) = diagnostic {
            return Err(format!("{name} needs a run without a drafter or DFusion seed"));
        }
        if sample_check {
            return Err("Standalone Direct block verification does not support sample checks".into());
        }
        if flags.contains(&"--prefix-cache") {
            return Err("Standalone Direct block verification requires generation without captures, taps or a prefix cache".into());
        }
    }
    let images = ["--image", "--image-raw", "--vision-max-patches"];
    let fp8 = precision.converts();
    if let Some(name) = diagnostic.filter(|_| fp8 || ctx != KV_CHUNK || flags.iter().any(|f| images.contains(f))) {
        return Err(format!("{name} runs the diagnostic engine that reads one row a step: BF16 text at context {KV_CHUNK} only. Leave it out for FP8, a longer context or images"));
    }
    let blocks = diagnostic.is_none();
    let save = flags.contains(&"--q4-save-prefill");
    let resume = flags.contains(&"--q4-resume-prefill");
    if resume && (save || flags.contains(&"--q4-save-readout")) {
        return Err("restore prefill in a separate run from saving or capturing readout".into());
    }
    if save && (temperature != 0.0 || flags.contains(&"--q4-save-readout")) {
        return Err("saving prefill requires a separate greedy request without a readout capture".into());
    }
    for &name in flags {
        match name {
            "--spec" | "--draft-model" | "--draft-k" | "--draft-tokens" | "--compare-k0" if verify => {}
            "--dfusion-file" if fusion => {}
            "--image" | "--image-raw" | "--vision-host" | "--vision-host-mb"
            | "--vision-max-patches" if blocks => {}
            "--q4-direct-g2r1" | "--q4-direct-plan" | "--q4-direct-nic" | "--q4-save-readout" => {}
            "--fp8-act" | "--fp8-cache" if blocks => {}
            "--kv-cache" | "--seed" | "--ple-tier" => {}
            // A repeat replays the first prompt and sampler. The separate
            // capture, forced-token and verification paths have their own state.
            "--repeat" if blocks && !verify && !sample_check
                && !flags.contains(&"--force-tokens-file") && !flags.contains(&"--score-rows") => {}
            "--prefix-cache" if !save && !resume && !flags.contains(&"--q4-save-readout") => {}
            "--top-p" | "--top-k" | "--min-p" | "--sampling" if !save => {}
            "--q4-save-prefill"
            | "--q4-resume-prefill"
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
            _ => return Err(format!("Qwen4 Direct does not support {name}")),
        }
    }
    if !temperature.is_finite()
        || temperature < 0.0
        || !(matches!(precision, WeightPrecision::Bf16 | WeightPrecision::Auto)
            || (blocks && fp8))
        || (ctx != KV_CHUNK && !(blocks && ctx.is_multiple_of(KV_CHUNK) && (KV_CHUNK..=1_048_576).contains(&ctx)))
    {
        return Err(
            "Qwen4 Direct requires BF16 (or converted FP8 without a diagnostic option), a context that is a multiple of 4096 up to 1048576, a finite nonnegative temperature and greedy saves".into(),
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

/// Text an option gives: itself, or a file. A parser only notes the file, and the command
/// reads it after the whole line, so a line that asks for help reads none.
pub(super) enum Text {
    Given(String),
    File(&'static str, String),
}

impl Text {
    pub(super) fn read(&self) -> Result<String, String> {
        match self {
            Self::Given(text) => Ok(text.clone()),
            Self::File(flag, path) => std::fs::read_to_string(path).map_err(|e| format!("read {flag} {path}: {e}")),
        }
    }
}

/// `--stop-limit`, as often as it is given: every value is checked, and the first one holds,
/// as it did when each was set at once and the limit could be set one time.
pub(super) fn note_stop_limit(held: &mut Option<std::time::Duration>, raw: &str) -> Result<(), String> {
    use gaudium::engine::direct_left::STOP_RANGE;
    let secs = raw.parse().ok().filter(|s| STOP_RANGE.contains(s));
    let secs = secs.ok_or_else(|| format!("--stop-limit expects {} to {} seconds, got '{raw}'", STOP_RANGE.start(), STOP_RANGE.end()))?;
    held.get_or_insert(std::time::Duration::from_secs(secs));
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

// TODO(proof #1217): Every static token of an admitted score request is within the model's vocabulary.
pub(super) fn check_score_ids(kind: &str, ids: &[i32], vocab: u64) -> Result<(), String> {
    if let Some((pos, &id)) = ids.iter().enumerate().find(|&(_, &id)| id < 0 || id as u64 >= vocab) {
        return Err(format!("--score-rows: {kind} token ID {id} at position {pos} is outside 0..{vocab}"));
    }
    Ok(())
}

/// `--score-rows` with one reference: `max_new` has to reach its end. (Several each run for their own length.)
// TODO(proof #1217): an admitted single reference has at most `max_new` tokens.
pub(super) fn check_score_budget(forced: &[i32], max_new: u64) -> Result<(), String> {
    let need = forced.len() as u64;
    if max_new < need {
        return Err(format!("--score-rows: --max-new {max_new} ends inside the reference of {need} tokens: give at least {need}"));
    }
    Ok(())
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

// TODO(proof #1217): an accepted list has one entry per request, and `@n` only names a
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

pub(super) use super::tokens::parse_force_tokens;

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


//! `--generate` CLI command implementation.

use std::env;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use gaudium::engine::fp8_graph::WeightPrecision;
use gaudium::engine::qwen3::spec::{OracleRequest, SpecConfig, SpecMethod};
use gaudium::engine::qwen3::{Qwen3Config, Qwen3GenParams, KV_CHUNK};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use gaudium::engine::qwen4::direct::{self as qwen4_direct, Options as Qwen4Options};
use gaudium::engine::{direct_target::DirectTarget, option_support::DirectEngine, GenEngine};
use gaudium::tokenizer::{
    format_gemma4_chat, format_qwen3_chat, gemma4_template_closes_thought, StreamDecoder,
};

use super::options::{
    can_score_rows, check_direct_options, check_forced, check_note, check_score_budget, check_score_ids,
    use_builtin_chat_form, logprob_line, parse_sampling, parse_switch, print_insight, prompt_params, sampling_label,
    tapped_params, teacher_nll_from_logprobs, teacher_prefix, write_prompt_ids, CliRequest,
    Forced, Text, MAX_PREFIX_SLOTS,
};

/// Parse a slice of forwarded `--generate` options (such as a vision-suite row's options)
/// through the real `--generate` parser and return the option flags read (never option values).
pub(super) fn parse_forwarded_flags(args: &[String]) -> Result<Vec<String>, String> {
    match super::turn::Turn::forwarded_flags(|turn| run_generate(args, turn))? {
        super::turn::Forwarded::Help => Ok(Vec::new()),
        super::turn::Forwarded::Flags(flags) => Ok(flags),
    }
}

/// Validate a complete assembled `--generate ...` child command line through the real
/// `--generate` parser (including whole-line requirements such as `--dfusion-file`,
/// `--force-tokens-file` for `--score-rows`, and `--spec` for speculative options) without
/// running global setup or reading any files.
pub(super) fn validate_complete_generate_flags(args: &[String]) -> Result<Vec<String>, String> {
    super::turn::Turn::validate_complete(&["--generate"], |turn| run_generate(args, turn))
}

pub(super) fn run_generate(args: &[String], turn: &mut super::turn::Turn) -> Result<(), String> {
    run_generate_with(
        args,
        turn,
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        |cfg, h6, options, readout, nic| qwen4_direct::load_with_profile(cfg, h6, None, options, readout, nic),
    )
}

pub(super) fn run_generate_with(
    args: &[String],
    turn: &mut super::turn::Turn,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    load_qwen4: impl FnOnce(&Qwen3Config, &Path, Qwen4Options, Option<&Path>, Option<&Path>) -> Result<Box<dyn GenEngine>, String>,
) -> Result<(), String> {
    let mut model_dir: Option<PathBuf> = env::var_os("GAUDIUM_MODEL").map(PathBuf::from);
    let mut kernels_dir: Option<PathBuf> = env::var_os("GAUDIUM_KERNELS").map(PathBuf::from);
    // (the files of the prompts, the oracle and the forced tokens are read after the options)
    let mut prompt: Option<Text> = None;
    let mut prompt_ids_raw: Option<Text> = None;
    let mut extra_prompt_ids_raw: Vec<Text> = Vec::new();
    let mut extra_prompt_texts: Vec<Text> = Vec::new();
    let mut chat = false;
    let mut no_think = false;
    let mut system_prompt: Option<String> = None;
    let mut max_ctx = KV_CHUNK;
    let mut cache_dir: Option<PathBuf> = None;
    let mut no_cache = false;
    let mut dump_tokens = false;
    let mut dump_logprobs = None;
    let mut verbose = false;
    let mut precision = WeightPrecision::Auto;
    let mut ple_tier = None;
    let mut lm_head = gaudium::engine::lm_head::LmHeadPrecision::Bf16;
    let mut fp8_act: Option<PathBuf> = None;
    let mut fp8_cache: Option<PathBuf> = None;
    let mut kv_dtype = gaudium::verified::KvDtype::KvBf16;
    let mut kv_cache_asked = false;
    let mut kv_fp8_values = None;
    let mut indexer_kv_dtype: Option<gaudium::verified::KvDtype> = None;
    let mut kv_scales: Option<PathBuf> = None;
    let mut rope_scaling = gaudium::engine::rope::RopeScaling::default();
    let mut moe_form = gaudium::verified::IkMoeForm::IkMoeAuto;
    let mut moe_cache_mb = 0u64;
    let mut moe_cache_host_mb = 0u64;
    let mut moe_cache_tier = gaudium::engine::qwen3::MoeCacheTier::Auto;
    let mut prefill_opts: Option<String> = None;
    let mut params = Qwen3GenParams::default();
    // (request, raw RGB8?, path / WxH:path): an image belongs to request 0 unless it follows a
    // flag that adds a further request
    let mut image_args: Vec<(CliRequest, bool, String)> = Vec::new();
    let mut image_req = CliRequest::First;
    let mut vision_max_patches = 0u64;
    let mut dump_prompt_ids = false;
    let mut vision_gelu_bf16 = false;
    let mut vision_host = false;
    let mut vision_host_mb = 0u64;
    let mut dump_vision_emb: Option<String> = None;
    // audio clips of request 0 (WAV files, in prompt order) and what the encoder is planned for
    let mut audio_args: Vec<String> = Vec::new();
    let mut audio_max_tokens: Option<u64> = None;
    let mut dump_audio_emb: Option<String> = None;
    let mut repeat = 1usize;
    let mut after_ids_file: Option<String> = None;
    let mut after_prompt: Option<Text> = None;
    let mut spec_method: Option<String> = None;
    let mut draft_model: Option<PathBuf> = None;
    let mut draft_k: Vec<u64> = Vec::new();
    let mut oracle_streams: Vec<(Text, Vec<usize>)> = Vec::new();
    let mut oracle_corrupt: Vec<usize> = Vec::new();
    let mut tree_spec: Option<String> = None;
    let mut draft_vocab: u64 = 0;
    let mut samplings: Vec<String> = Vec::new();
    let mut compare_k0 = false;
    let mut sweep_draft_k = false;
    let mut prefill_warm = 0u64;
    let mut request_reset: Option<String> = None;
    let mut prefix_slots = 0u64;
    let mut embed_mode = false;
    let mut embed_batch = gaudium::engine::embed::DEFAULT_EMBED_BATCH;
    let mut embed_pooling: Option<gaudium::model_spec::PoolingType> = None;
    let mut profile_windows: Vec<gaudium::synapse::profiler::ProfileWindow> = Vec::new();
    let mut draft_vocab_set = false;
    let mut draft_fp8: Option<bool> = None;
    let mut draft_head_fp8: Option<bool> = None;
    let mut draft_fp8_act: Option<PathBuf> = None;
    let mut draft_fp8_calibrate: Option<PathBuf> = None;
    let mut gdn_verify: Option<gaudium::engine::step_opts::GdnVerify> = None;
    let mut k0_pipeline: Option<bool> = None;
    let mut k0_hold: Option<u64> = None;
    let mut gdn_fast_rows: Option<bool> = None;
    let mut mtp_gate = false;
    let mut draft_ring: Option<bool> = None;
    let mut draft_gate: Option<f32> = None;
    let mut draft_gate_min: Option<u64> = None;
    let mut draft_gate_cut: Option<f32> = None;
    let mut draft_full_rows: Option<u64> = None;
    let mut draft_share_scratch: Option<bool> = None;
    let mut draft_gate_width: Option<bool> = None;
    let mut draft_block: Option<u64> = None;
    let mut draft_lookup: Option<u64> = None;
    let mut draft_lookup_match: Option<u64> = None;
    let mut draft_lookup_branch: Option<gaudium::verified::LookupMode> = None;
    let mut draft_lookup_branch_min: Option<u64> = None;
    let mut draft_lookup_branch_rows: Option<u64> = None;
    let mut draft_lookup_branch_low: Option<u64> = None;
    let mut draft_gate_fresh: Option<bool> = None;
    let mut draft_lookup_check = false;
    let mut width_sweep = false;
    let mut layer_skip_sched: Option<String> = None;
    let mut direct = super::direct::DirectArgs::default();
    let mut mg_dflash2: Option<PathBuf> = None;
    let mut nc_cards: Option<String> = None;
    let mut nc_transport = gaudium::engine::nemochonk::cards::transport::TransportConfig::default();
    let mut g4_check = false;
    let mut direct_nic = None;
    let mut q3_nic: Option<PathBuf> = None;
    // One staged profile for every Direct backend on the stock compute firmware.
    let mut stock_nic: Option<PathBuf> = None;
    let mut direct_g2r1 = None;
    let mut direct_plan = None;
    let mut save_readout = None;
    let mut save_prefill = None;
    let mut resume_prefill = None;
    let mut df_args = gaudium::dfusion::Arguments::default();
    let mut has_dfusion = false;
    let mut generation_flags = Vec::new();
    let mut force_files: Vec<String> = Vec::new();
    let mut score_rows_path: Option<PathBuf> = None;
    let mut retired: Option<&'static str> = None;

    let mut options = super::arguments::Arguments::new(args, turn.explicit_task());
    while let Some((flag, i)) = options.next() {
        if turn.reads(args, i) {
            return Ok(());
        }
        if flag.starts_with("--dfusion-") {
            has_dfusion = true;
            if flag == "--dfusion-file" {
                generation_flags.push(flag);
            }
            df_args.set(flag, options.value()?)?;
            continue;
        }
        if direct.read(&mut options, flag, false)? {
            if flag != "--h6" {
                generation_flags.push(flag);
            }
            continue;
        }
        generation_flags.push(flag);
        match flag {
            "--help" | "-h" => {}
            "--generate" => {}
            "--q3-direct-nic" | "--direct-nic" => {
                let slot = match flag {
                    "--q3-direct-nic" => &mut q3_nic,
                    _ => &mut stock_nic,
                };
                let path = options.path()?;
                if !path.is_absolute() || slot.replace(path).is_some() {
                    return Err(format!("{flag} requires one path and the NIC directory must be absolute"));
                }
            }
            "--q4-step-prefill" => {
                options.repeatable();
                retired.get_or_insert(super::direct::RETIRED_STEP);
            }
            "--q4-save-prefill" | "--q4-resume-prefill" => {
                let path = options.value()?;
                let slot = if flag == "--q4-save-prefill" {
                    &mut save_prefill
                } else {
                    &mut resume_prefill
                };
                if path.is_empty() || slot.replace(PathBuf::from(path)).is_some() {
                    return Err(format!("supply one directory for {flag}"));
                }
            }
            "--q4-direct-g2r1" | "--q4-direct-plan" => {
                let slot = if flag == "--q4-direct-g2r1" {
                    &mut direct_g2r1
                } else {
                    &mut direct_plan
                };
                if slot.replace(options.value()?).is_some() {
                    return Err(format!("duplicate {flag}"));
                }
            }
            "--q4-direct-nic" => {
                let path = options.path()?;
                if !path.is_absolute() || direct_nic.replace(path).is_some() {
                    return Err("--q4-direct-nic requires one absolute deployment directory".into());
                }
            }
            "--q4-save-readout" => {
                let path = options.value()?;
                if path.is_empty() || save_readout.replace(PathBuf::from(path)).is_some() {
                    return Err("--q4-save-readout requires one new file".into());
                }
            }
            "--mg-dflash2" => {
                if mg_dflash2.is_some() {
                    return Err("duplicate --mg-dflash2".into());
                }
                mg_dflash2 = Some(options.path()?);
            }
            "--g4-direct-check" => g4_check = true,
            "--cards" => {
                nc_cards = Some(options.value()?);
            }
            "--nemochonk-transport" => {
                nc_transport.kind = gaudium::engine::nemochonk::cards::transport::TransportKind::parse(
                    &options.value()?,
                )?;
            }
            "--nemochonk-net-fw" => nc_transport.allow_network_firmware = true,
            "--nemochonk-verify-transport" => nc_transport.verify_integrity = true,
            "--build-cache" => {
                options.repeatable();
                retired.get_or_insert(super::direct::RETIRED_BUILD_CACHE);
            }
            "--model" => model_dir = Some(options.path()?),
            "--kernels" => kernels_dir = Some(options.path()?),
            "--prompt" | "--prompt-file" => {
                if turn.explicit_task() && prompt.is_some() {
                    return Err("give one of --prompt and --prompt-file, once".into());
                }
                prompt = Some(if flag == "--prompt" {
                    Text::Given(options.text()?)
                } else {
                    Text::File("--prompt-file", options.value()?)
                });
            }
            "--prompt-ids" => {
                let ids = options.value()?;
                if turn.explicit_task() && matches!(prompt_ids_raw, Some(Text::File(..))) {
                    return Err("--prompt-ids cannot follow --prompt-ids-file. Put --prompt-ids first to keep both requests".into());
                }
                prompt_ids_raw = Some(Text::Given(ids));
            }
            "--prompt-ids-file" => {
                options.repeatable();
                let text = Text::File("--prompt-ids-file", options.value()?);
                if prompt_ids_raw.is_some() {
                    extra_prompt_ids_raw.push(text);
                    image_req = CliRequest::Ids(extra_prompt_ids_raw.len() - 1);
                } else {
                    prompt_ids_raw = Some(text);
                }
            }
            "--also-prompt-file" => {
                options.repeatable();
                extra_prompt_texts.push(Text::File("--also-prompt-file", options.value()?));
                image_req = CliRequest::Text(extra_prompt_texts.len() - 1);
            }
            "--also-prompt-ids-file" => {
                options.repeatable();
                extra_prompt_ids_raw.push(Text::File("--also-prompt-ids-file", options.value()?));
                image_req = CliRequest::Ids(extra_prompt_ids_raw.len() - 1);
            }
            "--chat" => chat = true,
            "--no-think" => no_think = true,
            "--system" => system_prompt = Some(options.text()?),
            "--max-new" => {
                params.max_new = options.value()?
                    .parse()
                    .map_err(|_| "invalid --max-new".to_string())?;
            }
            "--max-ctx" => {
                max_ctx = options.value()?
                    .parse()
                    .map_err(|_| "invalid --max-ctx".to_string())?;
            }
            "--temperature" => {
                params.temperature = options.value()?
                    .parse()
                    .map_err(|_| "invalid --temperature".to_string())?;
            }
            "--top-p" => {
                params.top_p = options.value()?
                    .parse()
                    .map_err(|_| "invalid --top-p".to_string())?;
            }
            "--top-k" => {
                params.top_k = options.value()?
                    .parse()
                    .map_err(|_| "invalid --top-k".to_string())?;
            }
            "--min-p" => {
                params.min_p = options.value()?
                    .parse()
                    .map_err(|_| "invalid --min-p".to_string())?;
            }
            "--seed" => {
                params.seed = options.value()?
                    .parse()
                    .map_err(|_| "invalid --seed".to_string())?;
            }
            "--sampling" => {
                options.repeatable();
                // Validate the syntax before setup. Apply the settings to the final defaults.
                let raw = options.value()?;
                parse_sampling(&raw, &params)?;
                samplings.push(raw);
            }
            "--coupled" => {
                params.coupled = parse_switch(&options.value()?, "--coupled")?
            }
            "--draft-trunc" => {
                params.draft_trunc =
                    parse_switch(&options.value()?, "--draft-trunc")?
            }
            "--sample-check" => params.sample_check = true,
            "--compare-k0" => compare_k0 = true,
            "--sweep-draft-k" => sweep_draft_k = true,
            "--build-cache-chunks" => {
                options.repeatable();
                let _ = options.optional_text();
                retired.get_or_insert(super::direct::RETIRED_BUILD_CACHE_CHUNKS);
            }
            "--profile-steps" => {
                options.repeatable();
                profile_windows.push(gaudium::synapse::profiler::ProfileWindow::parse(
                    &options.value()?,
                )?)
            }
            "--prefill-warm" => {
                prefill_warm = options.value()?
                    .parse()
                    .map_err(|_| "invalid --prefill-warm".to_string())?;
            }
            "--no-eos" => params.stop_on_eos = false,
            "--image" => {
                options.repeatable();
                image_args.push((image_req, false, options.value()?));
            }
            "--image-raw" => {
                options.repeatable();
                image_args.push((image_req, true, options.value()?));
            }
            "--vision-max-patches" => {
                vision_max_patches = options.value()?
                    .parse()
                    .map_err(|_| "invalid --vision-max-patches".to_string())?;
            }
            "--dump-prompt-ids" => dump_prompt_ids = true,
            "--vision-gelu-bf16" => vision_gelu_bf16 = true,
            "--vision-host" => vision_host = true,
            "--vision-host-mb" => {
                vision_host_mb = options.value()?
                    .parse()
                    .map_err(|_| "invalid --vision-host-mb".to_string())?;
            }
            "--dump-vision-emb" => dump_vision_emb = Some(options.value()?),
            "--audio" => {
                options.repeatable();
                audio_args.push(options.value()?);
            }
            "--audio-max-tokens" => {
                audio_max_tokens = Some(
                    options.value()?
                        .parse::<u64>()
                        .ok()
                        .filter(|&n| n <= gaudium::engine::gemma4::audio::MAX_REQUEST_TOKENS)
                        .ok_or("invalid --audio-max-tokens (0 to 16777216)")?,
                );
            }
            "--dump-audio-emb" => dump_audio_emb = Some(options.value()?),
            "--repeat" => {
                repeat = options.value()?
                    .parse()
                    .map_err(|_| "invalid --repeat".to_string())?;
            }
            "--after-ids-file" => after_ids_file = Some(options.value()?),
            "--after-prompt-file" => after_prompt = Some(Text::File("--after-prompt-file", options.value()?)),
            "--spec" => spec_method = Some(options.value()?),
            "--layer-skip" => layer_skip_sched = Some(options.value()?),
            "--k0-first" => compare_k0 = true,
            "--tree" => tree_spec = Some(options.value()?),
            "--draft-fp8" => {
                draft_fp8 = Some(parse_switch(
                    &options.value()?,
                    "--draft-fp8",
                )?)
            }
            "--draft-head" => {
                let s = options.value()?;
                draft_head_fp8 = Some(match s.trim().to_ascii_lowercase().as_str() {
                    "bf16" | "0" | "false" | "off" => false,
                    "fp8" | "1" | "true" | "on" => true,
                    other => {
                        return Err(format!(
                            "invalid --draft-head '{other}' (expected bf16 or fp8)"
                        ));
                    }
                });
            }
            "--draft-fp8-act" => {
                draft_fp8_act = Some(options.path()?)
            }
            "--draft-fp8-calibrate" => {
                draft_fp8_calibrate =
                    Some(options.path()?)
            }
            "--width-sweep" => width_sweep = true,
            "--gdn-fast-rows" => {
                gdn_fast_rows = Some(parse_switch(
                    &options.value()?,
                    "--gdn-fast-rows",
                )?)
            }
            "--mtp-gate" => mtp_gate = true,
            "--draft-ring" => {
                draft_ring = Some(parse_switch(
                    &options.value()?,
                    "--draft-ring",
                )?)
            }
            "--draft-lookup" => {
                let n: u64 = options.value()?
                    .parse()
                    .map_err(|_| "invalid --draft-lookup".to_string())?;
                if n > 30 {
                    return Err("--draft-lookup: at most 30 rows".into());
                }
                draft_lookup = Some(n);
            }
            "--draft-lookup-match" => {
                let n: u64 = options.value()?
                    .parse()
                    .map_err(|_| "invalid --draft-lookup-match".to_string())?;
                if !(2..=16).contains(&n) {
                    return Err("--draft-lookup-match: 2..=16 tokens".into());
                }
                draft_lookup_match = Some(n);
            }
            "--draft-lookup-branch" => {
                use gaudium::verified::LookupMode as M;
                draft_lookup_branch = Some(
                    match options.value()?.as_str() {
                        "off" => M::LookTail,
                        "cut" => M::LookCut,
                        "root" => M::LookRoot,
                        _ => return Err("--draft-lookup-branch: off, cut or root".into()),
                    },
                );
            }
            "--draft-lookup-branch-min" => {
                let n: u64 = options.value()?
                    .parse()
                    .map_err(|_| "invalid --draft-lookup-branch-min".to_string())?;
                if !(1..=16).contains(&n) {
                    return Err("--draft-lookup-branch-min: 1..=16 tokens".into());
                }
                draft_lookup_branch_min = Some(n);
            }
            "--draft-lookup-branch-low" => {
                let n: u64 = options.value()?
                    .parse()
                    .map_err(|_| "invalid --draft-lookup-branch-low".to_string())?;
                if !(1..=16).contains(&n) {
                    return Err("--draft-lookup-branch-low: 1..=16 tokens".into());
                }
                draft_lookup_branch_low = Some(n);
            }
            "--draft-lookup-branch-rows" => {
                let n: u64 = options.value()?
                    .parse()
                    .map_err(|_| "invalid --draft-lookup-branch-rows".to_string())?;
                if n > 31 {
                    return Err("--draft-lookup-branch-rows: at most 31 rows".into());
                }
                draft_lookup_branch_rows = Some(n);
            }
            "--draft-gate-fresh" => {
                draft_gate_fresh = Some(parse_switch(
                    &options.value()?,
                    "--draft-gate-fresh",
                )?)
            }
            "--draft-lookup-check" => draft_lookup_check = true,
            "--draft-block" => {
                let n: u64 = options.value()?
                    .parse()
                    .map_err(|_| "invalid --draft-block".to_string())?;
                if !(2..=32).contains(&n) {
                    return Err("--draft-block: a block has 2..=32 rows".into());
                }
                draft_block = Some(n);
            }
            "--draft-gate" => {
                let p: f32 = options.value()?
                    .parse()
                    .map_err(|_| "invalid --draft-gate".to_string())?;
                if !(p > 0.0 && p < 1.0) {
                    return Err("--draft-gate: a probability above 0 and below 1".into());
                }
                draft_gate = Some(p);
            }
            "--draft-gate-width" => {
                draft_gate_width = Some(parse_switch(
                    &options.value()?,
                    "--draft-gate-width",
                )?)
            }
            "--draft-gate-cut" => {
                let p: f32 = options.value()?
                    .parse()
                    .map_err(|_| "invalid --draft-gate-cut".to_string())?;
                if !(p > 0.0 && p < 1.0) {
                    return Err("--draft-gate-cut: a probability above 0 and below 1".into());
                }
                draft_gate_cut = Some(p);
            }
            "--draft-share-scratch" => {
                draft_share_scratch = Some(parse_switch(
                    &options.value()?,
                    "--draft-share-scratch",
                )?)
            }
            "--draft-full-rows" => {
                let n: u64 = options.value()?
                    .parse()
                    .map_err(|_| "invalid --draft-full-rows".to_string())?;
                if n == 0 || n > 32 {
                    return Err("--draft-full-rows: 1..=32 rows".into());
                }
                draft_full_rows = Some(n);
            }
            "--draft-gate-min" => {
                let n: u64 = options.value()?
                    .parse()
                    .map_err(|_| "invalid --draft-gate-min".to_string())?;
                if n > 31 {
                    return Err("--draft-gate-min: at most 31 drafts".into());
                }
                draft_gate_min = Some(n);
            }
            "--k0-pipeline" => {
                k0_pipeline = Some(parse_switch(
                    &options.value()?,
                    "--k0-pipeline",
                )?)
            }
            "--k0-hold" => {
                k0_hold = Some(
                    options.value()?
                        .parse()
                        .map_err(|_| "invalid --k0-hold (a number of tokens)".to_string())?,
                )
            }
            "--gdn-verify" => {
                let v = options.value()?;
                gdn_verify = Some(
                    gaudium::engine::step_opts::GdnVerify::parse(&v)
                        .ok_or_else(|| format!("--gdn-verify '{v}': checkpoint, replay or mme"))?,
                )
            }
            "--draft-vocab" => {
                draft_vocab_set = true;
                draft_vocab = options.value()?
                    .parse()
                    .map_err(|_| "invalid --draft-vocab".to_string())?
            }
            "--draft-model" => {
                draft_model = Some(options.path()?)
            }
            "--draft-k" => {
                draft_k = options.value()?
                    .split(',')
                    .map(|s| s.trim().parse::<u64>())
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| "invalid --draft-k".to_string())?;
            }
            "--oracle-file" => {
                options.repeatable();
                oracle_streams.push((Text::File("--oracle-file", options.value()?), oracle_corrupt.clone()));
            }
            "--oracle-corrupt" => {
                options.repeatable();
                oracle_corrupt = options.value()?
                    .split(',')
                    .map(|s| s.trim().parse::<usize>())
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| "invalid --oracle-corrupt".to_string())?;
            }
            "--cache-dir" => cache_dir = Some(options.path()?),
            "--no-cache" => no_cache = true,
            "--precision" => {
                let s = options.value()?;
                precision = WeightPrecision::parse(&s).ok_or_else(|| {
                    format!("invalid --precision '{s}' (auto, bf16, fp8, fp8-all, hybrid-moe-fp8, lbf16)")
                })?;
            }
            "--ple-tier" => ple_tier = Some(options.value()?.parse()?),
            "--lm-head" => {
                let s = options.value()?;
                lm_head = gaudium::engine::lm_head::LmHeadPrecision::parse(&s)
                    .ok_or_else(|| format!("invalid --lm-head '{s}' (bf16, fp8, fp8-amax)"))?;
            }
            "--fp8-act" => fp8_act = Some(options.path()?),
            "--fp8-cache" => fp8_cache = Some(options.path()?),
            "--kv-cache" => {
                let s = options.value()?;
                (kv_dtype, kv_fp8_values) = gaudium::core::kv_cache::parse_kv_cache(&s)
                    .ok_or_else(|| format!("invalid --kv-cache '{s}' (bf16, bf16-fp8, fp8, k8v4)"))?;
                kv_cache_asked = true;
            }
            "--indexer-cache" => {
                let s = options.value()?;
                indexer_kv_dtype = Some(match s.as_str() {
                    "fp8" => gaudium::verified::KvDtype::KvFp8,
                    "bf16" => gaudium::verified::KvDtype::KvBf16,
                    _ => return Err(format!("invalid --indexer-cache '{s}' (fp8, bf16)")),
                });
            }
            "--kv-scales" => kv_scales = Some(options.path()?),
            "--rope-scaling" => {
                rope_scaling = gaudium::engine::rope::RopeScaling::parse(&options.value()?)?;
            }
            "--moe-form" => {
                moe_form = match options.value()?.as_str() {
                    "auto" => gaudium::verified::IkMoeForm::IkMoeAuto,
                    "dense" => gaudium::verified::IkMoeForm::IkMoeDense,
                    "routed" => gaudium::verified::IkMoeForm::IkMoeRouted,
                    other => {
                        return Err(format!("invalid --moe-form '{other}' (auto, dense, routed)"))
                    }
                };
            }
            "--moe-cache-mb" => {
                let s = options.value()?;
                moe_cache_mb = s
                    .parse()
                    .map_err(|_| format!("invalid --moe-cache-mb '{s}' (MiB, 0 = off)"))?;
            }
            "--moe-cache-host-mb" => {
                let s = options.value()?;
                moe_cache_host_mb = s
                    .parse()
                    .map_err(|_| format!("invalid --moe-cache-host-mb '{s}' (MiB, 0 = no cap)"))?;
            }
            "--moe-cache-tier" => moe_cache_tier = options.value()?.parse()?,
            "--request-reset" => request_reset = Some(options.value()?),
            "--prefix-cache" => {
                let s = options.value()?;
                prefix_slots = s
                    .parse()
                    .ok()
                    .filter(|&n| gaudium::verified::ln_prefix_arg_ok(n, MAX_PREFIX_SLOTS))
                    .ok_or_else(|| {
                        format!("invalid --prefix-cache '{s}' (0..={MAX_PREFIX_SLOTS} positions)")
                    })?;
            }
            "--prefill" => {
                let s = options.value()?;
                gaudium::engine::qwen3::prefill::PrefillOpts::parse(&s)
                    .map_err(|e| format!("--prefill: {e}"))?;
                prefill_opts = Some(s);
            }
            "--embeddings" => embed_mode = true,
            "--embed-batch" => {
                let s = options.value()?;
                let raw = s
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| format!("invalid --embed-batch '{s}'"))?;
                embed_batch = gaudium::engine::embed::normalize_embed_batch(raw)?;
            }
            "--pooling" => {
                let s = options.value()?;
                embed_pooling = Some(
                    gaudium::model_spec::PoolingType::parse(&s).ok_or_else(|| {
                        format!("invalid --pooling '{s}' (last, mean, cls)")
                    })?,
                );
            }
            "--dump-tokens" => dump_tokens = true,
            "--dump-logprobs" => {
                let v = options.value()?;
                let top = v.parse().ok().filter(|&n| gaudium::logprobs::top_ok(n));
                dump_logprobs = Some(top.ok_or_else(|| format!("--dump-logprobs {v}: 0 to {}", gaudium::logprobs::max_top()))?);
            }
            "--force-tokens-file" => {
                options.repeatable();
                force_files.push(options.value()?);
            }
            "--score-rows" => {
                if score_rows_path.replace(options.path()?).is_some() {
                    return Err("give --score-rows once".into());
                }
            }
            "--verbose" | "-v" => verbose = true,
            other => return Err(format!("unknown argument '{other}'")),
        }
        options.finish_option()?;
    }
    // Options that can never succeed in any command or forwarded suite row are refused before
    // global setup or reading inputs. On a full line, confirm this parser owns the command first
    // so another command or `--help` is never pre-empted.
    let part = turn.part();
    let df_options = if part {
        if let Some(msg) = retired {
            return Err(msg.into());
        }
        df_args.check_part()?;
        None
    } else {
        turn.command()?;
        if let Some(msg) = retired {
            return Err(msg.into());
        }
        df_args.finish()?
    };
    direct.check_single()?;
    if after_ids_file.is_some() && after_prompt.is_some() {
        return Err("give --after-ids-file or --after-prompt-file, not both".into());
    }
    if resume_prefill.is_some() && (save_prefill.is_some() || save_readout.is_some()) {
        return Err("restore prefill in a separate run from saving or capturing readout".into());
    }
    if save_prefill.is_some() && save_readout.is_some() {
        return Err("saving prefill requires a separate greedy request without a readout capture".into());
    }
    // TODO(rusty-bends-overhaul): `--q4-save-readout` admits only one unforced greedy request
    // with no extra prompts, repeats, after-prompts, scoring, sampling or speculative modes.
    if save_readout.is_some() {
        let wrong_plan = if part {
            direct_plan.as_deref().is_some_and(|p| p != "token")
        } else {
            direct_plan.as_deref() != Some("token")
        };
        if wrong_plan
            || params.temperature != 0.0
            || !matches!(params.max_new, 1..=128)
            || !samplings.is_empty()
            || !force_files.is_empty()
            || score_rows_path.is_some()
            || !extra_prompt_ids_raw.is_empty()
            || !extra_prompt_texts.is_empty()
            || after_ids_file.is_some()
            || after_prompt.is_some()
            || repeat != 1
            || has_dfusion
            || spec_method.is_some()
            || draft_model.is_some()
        {
            return Err("--q4-save-readout needs --q4-direct-plan token and one unforced greedy request of 1..128 tokens".into());
        }
    }
    // `--g4-direct-check` runs a fixed single-prompt greedy self-check and never enters the
    // request loop that consumes forced streams, writes `--score-rows`, or runs extra requests.
    // TODO(rusty-bends-overhaul): `--g4-direct-check` refuses forced, scored, sampled,
    // speculative, media or multi-request runs before setup or card access.
    if g4_check {
        if !extra_prompt_ids_raw.is_empty() || !extra_prompt_texts.is_empty() {
            return Err("--g4-direct-check runs one prompt".into());
        }
        gaudium::engine::option_support::check_direct_nic(
            DirectEngine::Gemma4Check,
            stock_nic.is_some() || q3_nic.is_some() || direct_nic.is_some(),
        )?;
        if !force_files.is_empty()
            || score_rows_path.is_some()
            || dump_logprobs.is_some()
            || after_ids_file.is_some()
            || after_prompt.is_some()
            || repeat != 1
            || !samplings.is_empty()
            || params.temperature != 0.0
            || compare_k0
            || sweep_draft_k
            || width_sweep
            || spec_method.is_some()
            || draft_model.is_some()
            || has_dfusion
            || !image_args.is_empty()
            || !audio_args.is_empty()
        {
            return Err("--g4-direct-check runs one unforced greedy text prompt without scoring, repeats, drafters or media".into());
        }
    }
    if let Some(method) = spec_method.as_deref() {
        if !matches!(method, "dfusion" | "dspine" | "dflash2" | "mtp" | "assistant" | "layerskip" | "oracle") {
            return Err(format!(
                "unknown --spec method '{method}' (dspine, dfusion, dflash2, mtp, assistant, layerskip, oracle)"
            ));
        }
        if tree_spec.is_some() && !matches!(method, "mtp" | "oracle") {
            return Err("--tree needs --spec mtp or --spec oracle".into());
        }
        if layer_skip_sched.is_some() && method != "layerskip" {
            return Err("--layer-skip needs --spec layerskip".into());
        }
        if method == "dfusion" && draft_model.is_some() {
            return Err("--spec dfusion requires --dfusion-file and no --draft-model".into());
        }
    }
    if let Some(tree) = tree_spec.as_deref() {
        gaudium::tree::parse_tree_spec(tree).map_err(|e| e.to_string())?;
    }
    if part {
        if gdn_verify == Some(gaudium::engine::step_opts::GdnVerify::Mme) {
            generation_flags.push("--gdn-verify=mme");
        }
        turn.command_with_flags(&generation_flags)?;
    }
    if let Some(o) = &df_options {
        if o.model.is_some() || embed_mode {
            return Err("DFusion needs generation. Use --dfusion-model only with --serve".into());
        }
        if mg_dflash2.is_some() && draft_model.is_some() {
            return Err("choose one of --mg-dflash2 and --draft-model".into());
        }
    }
    if let Some(method) = spec_method.as_deref() {
        if method == "dfusion" && df_options.is_none() {
            return Err("--spec dfusion requires --dfusion-file and no --draft-model".into());
        }
        if method == "dspine" && draft_model.is_none() {
            return Err("--spec dspine needs --draft-model <dir>".into());
        }
        if method == "dflash2" && draft_model.is_none() && !(df_options.is_some() && mg_dflash2.is_some()) {
            return Err("--spec dflash2 needs --draft-model <dir>".into());
        }
    } else if df_options.is_some() {
        // DFusion infers `dfusion`, `dspine`, or `dflash2` once the model family is known;
        // `--draft-model` and `--draft-k` are valid here, but tree/layerskip/oracle options are not.
        if tree_spec.is_some() {
            return Err("--tree needs --spec mtp or --spec oracle".into());
        }
        if layer_skip_sched.is_some() {
            return Err("--layer-skip needs --spec layerskip".into());
        }
        if !oracle_streams.is_empty() {
            return Err("--oracle-file needs --spec oracle or --spec mtp".into());
        }
    } else if draft_model.is_some()
        || !draft_k.is_empty()
        || !oracle_streams.is_empty()
        || tree_spec.is_some()
        || draft_vocab_set
        || layer_skip_sched.is_some()
    {
        return Err(
            "--draft-model / --draft-k / --oracle-file / --tree / --draft-vocab / --layer-skip need --spec <method>"
                .into(),
        );
    }
    if score_rows_path.is_some() && force_files.is_empty() {
        return Err("--score-rows needs --force-tokens-file".into());
    }
    if turn.validating() {
        if gdn_verify == Some(gaudium::engine::step_opts::GdnVerify::Mme) {
            generation_flags.push("--gdn-verify=mme");
        }
        turn.stop_if_validating(&generation_flags)?;
    }
    let task = turn.explicit_task();
    if task {
        if model_dir.is_none() {
            return Err("missing --model <checkpoint> (or GAUDIUM_MODEL env var)".into());
        }
        if kernels_dir.is_none() {
            return Err("missing --kernels <dir> (or GAUDIUM_KERNELS env var)".into());
        }
        if prompt.is_some() && prompt_ids_raw.is_some() {
            return Err("choose a text prompt or prompt token IDs".into());
        }
    }
    let q4_profile = direct_nic.is_some();
    let stock_profile = stock_nic.is_some() || q3_nic.is_some();
    direct.check_front(turn.front(), q4_profile, stock_profile);
    // What the files of the options hold, in the order of the options' kinds. They are read
    // once, after the global options took effect.
    let read_inputs = || -> Result<_, String> {
        let read_all = |texts: &[Text]| texts.iter().map(Text::read).collect::<Result<Vec<_>, _>>();
        Ok((
            prompt.as_ref().map(Text::read).transpose()?,
            prompt_ids_raw.as_ref().map(Text::read).transpose()?,
            read_all(&extra_prompt_ids_raw)?,
            read_all(&extra_prompt_texts)?,
            after_prompt.as_ref().map(Text::read).transpose()?,
            oracle_streams
                .iter()
                .map(|(text, corrupt)| Ok((text.read()?, corrupt.clone())))
                .collect::<Result<Vec<_>, String>>()?,
            force_files.iter().map(|v| Forced::parse(v)).collect::<Result<Vec<_>, _>>()?,
        ))
    };
    // A task checks its checkpoint and settings before anything is set up. The older commands
    // set up first and read their input before the model, as scripts expect of them.
    let read_first = if task {
        None
    } else {
        direct.check_inferred_front(turn.front());
        turn.begin()?;
        Some(read_inputs()?)
    };
    let model_dir = model_dir.ok_or("missing --model <dir> (or GAUDIUM_MODEL env var)")?;
    let kernels_dir = kernels_dir.ok_or("missing --kernels <dir> (or GAUDIUM_KERNELS env var)")?;
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let prompt_commit = gaudium::engine::qwen4::direct::prefill_commit_asked()?;
    let text = gaudium::model_text::ModelText::open(&model_dir)?;
    let spec = text.spec();
    let selection = direct.single(|| DirectTarget::from_spec(&text, spec.as_ref().map_err(Clone::clone)?))?;
    if !generation_flags.contains(&selection.target.flag) {
        generation_flags.push(selection.target.flag);
    }
    let selected = selection.target.engine;
    if !direct.has_override() {
        super::direct::check_controls(selected, turn.front(), q4_profile, stock_profile);
    }
    let q3 = selected == DirectEngine::Qwen3;
    let q4 = selected == DirectEngine::Qwen4;
    let muse = selected == DirectEngine::MuseGlimmer;
    let gemma = selected == DirectEngine::Gemma4;
    let inkling = selected == DirectEngine::Inkling2;
    let nemo = selected == DirectEngine::NemoChonk;
    if !args.first().is_some_and(|a| a == "--generate") {
        return Err("Direct requires --generate first without global runtime options except Direct NIC taps".into());
    }
    if !q4 && (save_prefill.is_some() || resume_prefill.is_some()) {
        return Err("prefill snapshots require Qwen4 Direct".into());
    }
    if (q3 || q4) && spec_method.as_deref() == Some("mtp") {
        return Err("Direct checkpoint MTP for Qwen is pending (#784). Use ordinary decoding or a supported external drafter".into());
    }
    if let Some(o) = &df_options {
        if o.model.is_some() || embed_mode {
            return Err("DFusion needs generation. Use --dfusion-model only with --serve".into());
        }
        if let Some(dir) = &mg_dflash2 {
            if draft_model.replace(dir.clone()).is_some() {
                return Err("choose one of --mg-dflash2 and --draft-model".into());
            }
        }
        if spec_method.is_none() {
            let method = if draft_model.is_none() {
                "dfusion"
            } else if q3
                && !draft_model.as_deref().is_some_and(gaudium::engine::qwen3::spec::dflash2::DFlash2Cfg::names_itself)
            {
                "dspine"
            } else {
                "dflash2"
            };
            spec_method = Some(method.to_owned());
        }
        if q4 {
            generation_flags.push("--dfusion-file");
            direct_plan.get_or_insert_with(|| "token".to_owned());
            direct_g2r1.get_or_insert_with(|| "reports".to_owned());
        }
        if muse {
            mg_dflash2 = draft_model.clone();
        }
    }
    if save_readout.is_some() && !q4 {
        return Err("--q4-save-readout needs --q4-direct-plan token and one unforced greedy request of 1..128 tokens".into());
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if prompt_commit && !q4 {
        return Err("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT=1 requires a Qwen4 Direct model".into());
    }
    if !q4 && direct_nic.is_some() {
        return Err("--q4-direct-nic requires --q4-direct".into());
    }
    if !q4 && (direct_g2r1.is_some() || direct_plan.is_some()) {
        return Err("--q4-direct-g2r1 and --q4-direct-plan require --q4-direct".into());
    }
    let (q3_nic, [mg_nic, g4_nic, ik2_nic, nc_nic]) = gaudium::observatory::stock_profiles(stock_nic, q3_nic, q3, [muse, gemma, inkling, nemo])?;
    if mg_dflash2.is_some() && !muse {
        return Err("--mg-dflash2 requires --mg-direct".into());
    }
    if g4_check && !gemma {
        return Err("--g4-direct-check requires --g4-direct".into());
    }
    if muse {
        if spec_method.as_deref().is_some_and(|method|
            df_options.is_none() || !matches!(method, "dfusion" | "dflash2"))
        {
            return Err("Direct Muse Glimmer accepts --mg-dflash2 for the assistant or --dfusion-file for a seed".into());
        }
        if max_ctx > 1_048_576 {
            return Err("Direct Muse Glimmer supports --max-ctx up to 1048576".into());
        }
    }
    if q3 && (!profile_windows.is_empty() || audio_max_tokens.is_some_and(|n| n != 0)) {
        return Err("Direct Qwen3 does not profile Synapse steps or accept audio".into());
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let (direct_options, diagnostic) = {
        let diagnostic = |options: Qwen4Options| options.diagnostic_flags(
            save_readout.is_some(),
            save_prefill.is_some(),
            resume_prefill.is_some(),
            !profile_windows.is_empty(),
            direct_nic.is_some(),
        );
        let options = Qwen4Options::choose(
            direct_g2r1.as_deref(), direct_plan.as_deref(), diagnostic(Qwen4Options::TOKEN).is_some(),
        )?;
        (options, diagnostic(options))
    };
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let diagnostic = None;

    // Admission and generation use the same resolved sampler settings.
    let mut settings = if samplings.is_empty() {
        vec![params.clone()]
    } else {
        samplings.iter().map(|raw| parse_sampling(raw, &params)).collect::<Result<Vec<_>, _>>()?
    };
    if q4 {
        if !cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            return Err("Qwen4 direct comparisons require Linux x86-64".into());
        }
        if resume_prefill.is_some() && profile_windows.iter().any(|w| w.prefill) {
            return Err("restored prefixes have no prefill steps to profile".into());
        }
        if spec_method.as_deref().is_some_and(|m| !matches!(m, "dflash2" | "dfusion")) {
            return Err("Direct Qwen4 supports DFlash2 or a DFusion seed".into());
        }
        if !image_args.is_empty() || vision_max_patches > 0 {
            vision_host = true;
        }
        let sample_check = settings.iter().any(|p| p.sample_check);
        check_direct_options(&generation_flags, settings[0].temperature, precision, max_ctx, diagnostic, sample_check)?;
        let bf16_keys = kv_dtype == gaudium::verified::KvDtype::KvBf16;
        if let Some(name) = diagnostic.filter(|_| !bf16_keys || kv_fp8_values == Some(true)) {
            return Err(format!("{name} runs the diagnostic engine that requires --kv-cache bf16"));
        }
        if !bf16_keys {
            return Err("Qwen4 Direct accepts --kv-cache bf16 or bf16-fp8".into());
        }
        if repeat == 0 {
            return Err("--repeat must be at least 1".into());
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        for setting in &settings {
            qwen4_direct::validate_sampler(setting)?;
        }
    }

    let spec = spec?;
    if (spec.is_embedding || embed_mode) && spec.family != gaudium::model_spec::ModelFamily::Qwen3 {
        return Err("Direct embeddings require a dense Qwen3 checkpoint".into());
    }
    selection.check(DirectTarget::from_spec(&text, &spec)?)?;
    // Nothing has been read but the checkpoint's description, and nothing set up. From here on
    // the global options are in effect.
    let inputs = match read_first {
        Some(inputs) => inputs,
        None => {
            turn.begin()?;
            read_inputs()?
        }
    };
    // TODO(rusty-bends-overhaul): construct Qwen3Config only after `turn.begin()` so global
    // options (weight patches, probes, steering, prefix park and prompt store) are installed
    // before their OnceLocks are read.
    let mut cfg = Qwen3Config::new(model_dir, kernels_dir);
    cfg.q4_save_prefill = save_prefill;
    cfg.q4_resume_prefill = resume_prefill;
    cfg.step.profile = profile_windows;
    let (prompt, prompt_ids_raw, extra_prompt_ids_raw, extra_prompt_texts, after_prompt, oracle_streams, mut force_list) = inputs;
    if let [Forced::Ids(ids)] = &force_list[..] {
        params.force_tokens = Some(ids.clone());
        force_list.clear();
    }
    gaudium::observatory::validate_targets(&[
        (q4, direct_nic.is_some()),
        (q3, q3_nic.is_some()),
        (muse, mg_nic.is_some()),
        (gemma, g4_nic.is_some()),
        (inkling, ik2_nic.is_some()),
        (nemo, nc_nic.is_some()),
    ])?;
    let tok = std::sync::Arc::new(text.tokenizer_for(&spec)?);
    if !gaudium::engine::direct_masks_suppressed(spec.family) {
        let ids = text.suppressed_ids()?;
        if !ids.is_empty() {
            params.penalties.vocab = gaudium::verified::pen_emit_vocab(spec.vocab, tok.vocab_size() as u64);
            params.penalties.ban(&ids)?;
        }
    }
    let is_inkling2 = spec.family == gaudium::model_spec::ModelFamily::Inkling2;
    let is_qwen4 = spec.family == gaudium::model_spec::ModelFamily::Qwen4Moe;
    // `--chat`: the family's built-in chat form, or the model's own template (`mt_cli_chat`)
    let template = text.chat_template_source();
    let builtin_chat = use_builtin_chat_form(spec.family, template.is_some());
    let one_turn = if gaudium::verified::mt_cli_wants_template(chat, builtin_chat) {
        gaudium::server::OneTurnTemplate::load(&text)?
    } else {
        None
    };
    let chat_form = gaudium::verified::mt_cli_chat(
        tok.token_id("<|turn>").is_some(),
        builtin_chat,
        one_turn.is_some(),
    );
    let gemma_closes = template.is_some_and(|t| gemma4_template_closes_thought(&t));
    // a Qwen4 or Mistral v15 Tekken checkpoint encodes chats with its segment protocol, as the server does
    let qwen4_protocol = text.uses_qwen4_protocol();
    let tekken_meta = text.tekken_meta().transpose()?;
    let segment_protocol = qwen4_protocol || tekken_meta.is_some();
    let generation_eos = text.generation_eos_ids();
    drop(text);
    for id in tok
        .token_id("<|im_end|>")
        .into_iter()
        .chain(
            tekken_meta
                .as_ref()
                .and_then(|_| tok.token_id(gaudium::model_text::mistral_chat::EOS)),
        )
        .chain(generation_eos)
    {
        if !params.extra_eos_ids.contains(&id) {
            params.extra_eos_ids.push(id);
        }
    }
    for setting in &mut settings {
        setting.penalties = params.penalties.clone();
        setting.force_tokens.clone_from(&params.force_tokens);
        setting.extra_eos_ids.clone_from(&params.extra_eos_ids);
    }
    // Image input: prepare on the host first, so the tower is planned for these image sizes.
    // `request_images[r]`: the images of request r (request 0, the further token-ID requests in
    // order, then the further text requests in order: the order of `all_prompts` below).
    let n_ids = extra_prompt_ids_raw.len();
    let n_requests = 1 + n_ids + extra_prompt_texts.len();
    let mut request_images: Vec<Option<gaudium::vision::cli::CliImages>> = Vec::new();
    for r in 0..n_requests {
        let args: Vec<(bool, String)> = image_args
            .iter()
            .filter(|(q, _, _)| q.index(n_ids) == r)
            .map(|(_, raw, a)| (*raw, a.clone()))
            .collect();
        request_images.push(gaudium::vision::cli::prepare_cli_images(
            &cfg.model_dir,
            &args,
            vision_max_patches,
        )?);
    }
    let vision_in = request_images[0].as_ref();
    let prompt = match (vision_in, prompt) {
        (Some(v), p) if prompt_ids_raw.is_none() => {
            let text = p.unwrap_or_else(|| "Describe this image.".to_string());
            // Segment protocols emit image blocks as control segments inside `encode_text` so
            // special tokens are recognized without exposing user prose to special-token parsing.
            Some(if chat && segment_protocol {
                text
            } else {
                v.with_placeholders(&text)
            })
        }
        (_, p) => p,
    };
    // Audio input (request 0): the frontend's features of every clip, and their placeholder runs
    // in a text prompt (token-ID prompts carry them already).
    let mut audio_clips: Vec<gaudium::audio::ClipFeatures> = Vec::new();
    if !audio_args.is_empty() {
        let tokens = audio_max_tokens.unwrap_or(gaudium::engine::gemma4::audio::DEFAULT_CLIP_TOKENS);
        let (dims, budget) = gaudium::engine::gemma4::audio::audio_model(&cfg.model_dir, tokens)?
            .ok_or("--audio: this model has no audio input")?;
        for path in &audio_args {
            let bytes = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
            audio_clips.push(
                gaudium::engine::gemma4::audio::clip_from_wav(&dims, &budget, &bytes)
                    .map_err(|e| format!("{path}: {}", e.reason()))?,
            );
        }
    }
    let prompt = match prompt {
        // a clip without a prompt is asked for its transcription (as an image is described)
        p if !audio_clips.is_empty() && prompt_ids_raw.is_none() => {
            let tokens: Vec<usize> = audio_clips.iter().map(|c| c.tokens).collect();
            Some(gaudium::audio::with_placeholders(
                p.as_deref().unwrap_or("Transcribe this audio clip."),
                &tokens,
            ))
        }
        p => p,
    };
    let parse_ids_csv = |csv: &str| -> Result<Vec<i32>, String> {
        csv.split(|c: char| c == ',' || c.is_whitespace())
            .filter(|s| !s.trim().is_empty())
            .map(|s| {
                s.trim()
                    .parse::<i32>()
                    .map_err(|_| format!("invalid token id '{s}'"))
            })
            .collect::<Result<Vec<_>, _>>()
    };
    // a text prompt as token ids, through the chat form when `--chat` is given
    let encode_text =
        |raw_prompt: String, imgs: Option<&gaudium::vision::cli::CliImages>| -> Result<Vec<i32>, String> {
            use gaudium::verified::MtChatForm;
            let sys = system_prompt.as_deref();
            // Mistral v15 / Tekken: segment-safe chat protocol with reasoning effort and images.
            if chat && tekken_meta.is_some() {
                let (n_images, block) = match imgs {
                    Some(v) => (v.images.len(), v.spec.image_block.as_str()),
                    None => (0, ""),
                };
                let effort = if no_think { Some("low") } else { None };
                return gaudium::model_text::encode_mistral_one_turn_with_images(
                    &tok,
                    &raw_prompt,
                    sys,
                    effort,
                    tekken_meta.as_ref(),
                    n_images,
                    block,
                );
            }
            // Qwen4: the prompt and system text are data, so control-token strings in them stay
            // text; image placeholders are emitted as control segments.
            if chat && qwen4_protocol {
                let (n_images, block) = match imgs {
                    Some(v) => (v.images.len(), v.spec.image_block.as_str()),
                    None => (0, ""),
                };
                return gaudium::model_text::encode_qwen4_one_turn_with_images(
                    &tok,
                    &raw_prompt,
                    sys,
                    !no_think,
                    n_images,
                    block,
                );
            }
            let formatted = match (chat, chat_form) {
                (false, _) => raw_prompt,
                (true, MtChatForm::MtChatGemma) => {
                    format_gemma4_chat(&raw_prompt, sys, !no_think, gemma_closes)
                }
                (true, MtChatForm::MtChatChatml) => format_qwen3_chat(&raw_prompt, sys, !no_think),
                (true, MtChatForm::MtChatTemplate) => one_turn
                    .as_ref()
                    .ok_or("--chat: the model's chat template was not loaded")?
                    .render(&raw_prompt, sys, !no_think)?,
                (true, MtChatForm::MtChatNone) => {
                    return Err("--chat: the model has no chat template".into())
                }
            };
            Ok(tok.encode(&formatted, true))
        };
    let prompt_ids: Vec<i32> = if let Some(csv) = prompt_ids_raw {
        parse_ids_csv(&csv)?
    } else {
        encode_text(
            prompt.unwrap_or_else(|| "The capital of France is".to_string()),
            vision_in,
        )?
    };
    // `--also-prompt-file`: more text requests for the same loaded engine
    let extra_text_ids: Vec<Vec<i32>> = extra_prompt_texts
        .into_iter()
        .enumerate()
        .map(|(k, text)| match &request_images[1 + n_ids + k] {
            Some(v) if chat && segment_protocol => encode_text(text, Some(v)),
            Some(v) => encode_text(v.with_placeholders(&text), None),
            None => encode_text(text, None),
        })
        .collect::<Result<_, _>>()?;
    // `--after-prompt-file`: a text request after all others, formatted like --prompt
    let after_ids: Option<Vec<i32>> = match (&after_prompt, &after_ids_file) {
        (Some(text), _) => Some(encode_text(text.clone(), None)?),
        (None, Some(path)) => Some(gaudium::vision::cli::parse_ids(
            &std::fs::read_to_string(path)
                .map_err(|e| format!("read --after-ids-file {path}: {e}"))?,
        )?),
        (None, None) => None,
    };
    let prompt_ids = match vision_in {
        Some(v) => v.expand_prompt(&prompt_ids)?,
        None => prompt_ids,
    };
    if verbose {
        eprintln!(
            "[gaudium] prompt_tokens={} ids={:?}",
            prompt_ids.len(),
            &prompt_ids[..prompt_ids.len().min(32)]
        );
    }

    cfg.max_ctx = max_ctx;
    // the encoder is planned when a clip is given (a request's clips up to the processor's cut)
    cfg.audio_max_tokens = audio_max_tokens.unwrap_or(if audio_clips.is_empty() {
        0
    } else {
        gaudium::engine::gemma4::audio::DEFAULT_CLIP_TOKENS
    });
    cfg.cache_dir = cache_dir;
    cfg.no_cache = no_cache;
    cfg.verbose = verbose;
    cfg.precision = precision;
    cfg.ple_tier = ple_tier;
    cfg.lm_head = lm_head;
    cfg.fp8_act = fp8_act;
    cfg.fp8_cache = fp8_cache;
    cfg.kv_dtype = kv_dtype;
    if nemo && !kv_cache_asked {
        if let Ok(nc_spec) = gaudium::engine::nemochonk::spec::NemoChonkSpec::from_dir(&cfg.model_dir) {
            cfg.kv_dtype = match nc_spec.default_state_opts(1, 1).kv_format {
                gaudium::engine::nemochonk::spec::KvCacheFormat::Fp8Group128F32Scale
                | gaudium::engine::nemochonk::spec::KvCacheFormat::Fp8Group128Ue8m0 => {
                    gaudium::verified::KvDtype::KvFp8
                }
                gaudium::engine::nemochonk::spec::KvCacheFormat::Bf16 => {
                    gaudium::verified::KvDtype::KvBf16
                }
            };
        }
    }
    cfg.kv_fp8_values = kv_fp8_values;
    if indexer_kv_dtype.is_some() && !nemo {
        return Err("--indexer-cache is supported on NemoChonk Direct models only".into());
    }
    cfg.indexer_kv_dtype = indexer_kv_dtype;
    if nemo {
        gaudium::engine::nemochonk::runtime::engine::resolve_kv_format(
            cfg.kv_dtype,
            cfg.kv_fp8_values == Some(true),
        )?;
        gaudium::engine::nemochonk::runtime::engine::resolve_indexer_format(cfg.indexer_kv_dtype)?;
    }
    cfg.kv_scales = kv_scales;
    cfg.rope_scaling = rope_scaling;
    cfg.moe_form = moe_form;
    cfg.moe_routed = matches!(moe_form, gaudium::verified::IkMoeForm::IkMoeRouted);
    cfg.moe_cache_mb = moe_cache_mb;
    cfg.moe_cache_host_mb = moe_cache_host_mb;
    cfg.moe_cache_tier = moe_cache_tier;
    cfg.prefill_warm_rows = prefill_warm;
    cfg.request_reset = request_reset;
    cfg.prefix_slots = prefix_slots;
    cfg.prefix_cache_asked = prefix_slots > 0;
    cfg.embed_mode = embed_mode;
    cfg.embed_batch = embed_batch;
    cfg.embed_pooling = embed_pooling;
    if let Some(v) = draft_fp8 {
        cfg.step.draft_fp8 = Some(v);
    }
    if let Some(v) = draft_head_fp8 {
        cfg.step.draft_head_fp8 = Some(v);
    }
    if draft_fp8_act.is_some() {
        cfg.step.draft_fp8_act = draft_fp8_act;
    }
    cfg.step.draft_fp8_calibrate = draft_fp8_calibrate;
    if let Some(v) = gdn_verify {
        cfg.step.gdn_verify = v;
        cfg.step.gdn_verify_asked = true;
    }
    if let Some(v) = k0_pipeline {
        cfg.step.k0_pipeline = v;
    }
    if let Some(v) = k0_hold {
        cfg.step.k0_hold = v;
    }
    if gdn_fast_rows.is_some() {
        cfg.step.gdn_fast_rows = gdn_fast_rows;
    }
    if draft_ring.is_some() {
        cfg.step.draft_ring = draft_ring;
    }
    if draft_gate.is_some() {
        cfg.step.draft_gate = draft_gate;
    }
    if draft_gate_min.is_some() {
        cfg.step.draft_gate_min = draft_gate_min;
    }
    if draft_gate_cut.is_some() {
        cfg.step.draft_gate_cut = draft_gate_cut;
    }
    if draft_full_rows.is_some() {
        cfg.step.draft_full_rows = draft_full_rows;
    }
    if draft_share_scratch.is_some() {
        cfg.step.draft_share_scratch = draft_share_scratch;
    }
    if draft_gate_width.is_some() {
        cfg.step.draft_gate_width = draft_gate_width;
    }
    if draft_block.is_some() {
        cfg.step.draft_block = draft_block;
    }
    if draft_lookup.is_some() {
        cfg.step.draft_lookup = draft_lookup;
    }
    if draft_lookup_match.is_some() {
        cfg.step.draft_lookup_match = draft_lookup_match;
    }
    if draft_lookup_branch.is_some() {
        cfg.step.draft_lookup_branch = draft_lookup_branch;
    }
    if draft_lookup_branch_min.is_some() {
        cfg.step.draft_lookup_branch_min = draft_lookup_branch_min;
    }
    if draft_lookup_branch_rows.is_some() {
        cfg.step.draft_lookup_branch_rows = draft_lookup_branch_rows;
    }
    if draft_lookup_branch_low.is_some() {
        cfg.step.draft_lookup_branch_low = draft_lookup_branch_low;
    }
    if draft_gate_fresh.is_some() {
        cfg.step.draft_gate_fresh = draft_gate_fresh;
    }
    if draft_lookup_check {
        cfg.step.draft_lookup_check = true;
    }
    if mtp_gate {
        cfg.step.mtp_gate = true;
    }
    if draft_vocab_set {
        // the block drafters' and Qwen4 MTP's readout rows
        cfg.step.draft_vocab = Some(draft_vocab);
        draft_vocab = 0;
    }
    cfg.prefill = prefill_opts;
    let with_images: Vec<&gaudium::vision::cli::CliImages> = request_images.iter().flatten().collect();
    if df_options.is_some() && !audio_clips.is_empty() {
        return Err("DFusion supports text generation and Direct host images".into());
    }
    cfg.vision_gelu_bf16 = vision_gelu_bf16;
    if !with_images.is_empty() {
        gaudium::vision::cli::configure_requests(&with_images, &mut cfg, vision_max_patches);
    } else if vision_max_patches > 0 {
        cfg.vision_max_patches = vision_max_patches;
    }
    if vision_host {
        cfg.vision_device = gaudium::verified::VisDevice::VisHost;
        cfg.vision_precompile.clear();
    }
    cfg.vision_host_budget_bytes = vision_host_mb.saturating_mul(1 << 20);
    // audio soft tokens land in the image path's feature buffer: an audio run plans the image
    // path too (the largest image of --vision-max-patches, else the server's default)
    if cfg.audio_max_tokens > 0 && cfg.vision_max_patches == 0 {
        cfg.vision_max_patches = if vision_max_patches > 0 {
            vision_max_patches
        } else {
            gaudium::server::DEFAULT_VISION_MAX_PATCHES
        };
    }
    let sweep_widths: Vec<u64> = draft_k.clone();
    if let Some(method) = spec_method {
        // (Inkling 2's MTP head and Qwen4-MoE drafters take their engine's own widths)
        let engine_widths = (method == "mtp" && (is_inkling2 || is_qwen4))
            || (method == "dflash2" && is_qwen4);
        if draft_k.is_empty() && !engine_widths {
            draft_k.push(match method.as_str() {
                "dflash2" | "dfusion" if muse => 15,
                "dflash2" | "dfusion" => 7,
                "mtp" | "assistant" => 4,
                "layerskip" => {
                    let is_moe = gaudium::model_spec::ModelSpec::from_config_file(
                        cfg.model_dir.join("config.json"),
                    )
                    .ok()
                    .is_some_and(|s| s.is_moe());
                    if is_moe { 2 } else { 1 }
                }
                _ => 15,
            });
        }
        // a draft tree: one step verifies all its nodes (rows = nodes, so `nodes - 1` drafts)
        let tree = match &tree_spec {
            Some(t) if method == "mtp" || method == "oracle" => {
                let shape = gaudium::tree::parse_tree_spec(t).map_err(|e| e.to_string())?;
                draft_k = vec![(shape.n_nodes() as u64).saturating_sub(1)];
                Some(shape)
            }
            Some(_) => return Err("--tree needs --spec mtp or --spec oracle".into()),
            None => None,
        };
        let known_streams = || -> Result<Vec<OracleRequest>, String> {
            let mut requests = Vec::new();
            for (csv, corrupt) in &oracle_streams {
                requests.push(OracleRequest {
                    stream: parse_ids_csv(csv)?,
                    corrupt: corrupt.clone(),
                });
            }
            Ok(requests)
        };
        if draft_vocab > 0 && method != "mtp" {
            return Err("--draft-vocab needs --spec mtp, dspine or dflash2".into());
        }
        let method = match method.as_str() {
            "dfusion" if df_options.is_some() && draft_model.is_none() => SpecMethod::DFusion,
            "dfusion" => return Err("--spec dfusion requires --dfusion-file and no --draft-model".into()),
            "mtp" => SpecMethod::Mtp {
                reference: if tree.is_some() {
                    known_streams()?.into_iter().map(|r| r.stream).collect()
                } else {
                    Vec::new()
                },
                tree,
                draft_vocab,
            },
            "oracle" if tree.is_some() => SpecMethod::OracleTree {
                requests: known_streams()?,
                shape: tree.expect("checked"),
            },
            "dspine" => SpecMethod::DSpine {
                draft_model: draft_model
                    .ok_or_else(|| "--spec dspine needs --draft-model <dir>".to_string())?,
            },
            "dflash2" => SpecMethod::DFlash2 {
                draft_model: draft_model
                    .ok_or_else(|| "--spec dflash2 needs --draft-model <dir>".to_string())?,
            },
            "assistant" => SpecMethod::Assistant {
                // a size's drafter is published beside it as `<model>-assistant`
                draft_model: draft_model.unwrap_or_else(|| {
                    let mut name = cfg
                        .model_dir
                        .as_os_str()
                        .to_string_lossy()
                        .trim_end_matches('/')
                        .to_owned();
                    name.push_str("-assistant");
                    PathBuf::from(name)
                }),
            },
            "layerskip" => SpecMethod::LayerSkip {
                schedule: layer_skip_sched.clone().unwrap_or_default(),
            },
            "oracle" => {
                let mut requests = Vec::new();
                for (csv, corrupt) in &oracle_streams {
                    requests.push(OracleRequest {
                        stream: parse_ids_csv(csv)?,
                        corrupt: corrupt.clone(),
                    });
                }
                SpecMethod::Oracle { requests }
            }
            other => {
                return Err(format!(
                    "unknown --spec method '{other}' (dspine, dfusion, dflash2, mtp, assistant, layerskip, oracle)"
                ))
            }
        };
        if layer_skip_sched.is_some() && !matches!(method, SpecMethod::LayerSkip { .. }) {
            return Err("--layer-skip needs --spec layerskip".into());
        }
        cfg.spec = Some(SpecConfig { method, draft_k });
    } else if draft_model.is_some()
        || !draft_k.is_empty()
        || !oracle_streams.is_empty()
        || tree_spec.is_some()
        || draft_vocab > 0
        || layer_skip_sched.is_some()
    {
        return Err(
            "--draft-model / --draft-k / --oracle-file / --tree / --draft-vocab / --layer-skip need --spec <method>"
                .into(),
        );
    }

    // The requests, built on the host before anything is loaded. Every `--prompt-ids-file`
    // after the first is one more request served by the same loaded engine.
    let mut all_prompts: Vec<Vec<i32>> = vec![prompt_ids];
    for csv in &extra_prompt_ids_raw {
        all_prompts.push(parse_ids_csv(csv)?);
    }
    all_prompts.extend(extra_text_ids);
    // a further request's image-pad placeholders become its images' token runs
    gaudium::vision::cli::expand_requests(&mut all_prompts[1..], &request_images[1..])?;
    if !force_list.is_empty() {
        let runs = if width_sweep || sweep_draft_k { 2 } else { samplings.len().max(1) };
        check_forced(&force_list, all_prompts.len(), runs)?;
    }
    if score_rows_path.is_some() {
        if settings.iter().any(|setting| !can_score_rows(setting)) {
            return Err("--score-rows requires greedy sampling without penalties, bias or grammar".into());
        }
        for ids in all_prompts.iter().chain(after_ids.iter()) {
            check_score_ids("prompt", ids, spec.vocab)?;
        }
        for ids in params.force_tokens.iter().chain(force_list.iter().filter_map(|f| match f {
            Forced::Ids(ids) => Some(ids),
            _ => None,
        })) {
            check_score_ids("forced", ids, spec.vocab)?;
        }
        if let Some(ids) = &params.force_tokens {
            check_score_budget(ids, params.max_new)?;
        }
    }
    if dump_prompt_ids {
        write_prompt_ids(io::stderr().lock(), &all_prompts, after_ids.as_deref())
            .map_err(|e| format!("write prompt IDs: {e}"))?;
    }
    if let Some(path) = env::var_os("GAUDIUM_Q4_CAPTURE_W12").or_else(|| env::var_os("GAUDIUM_Q4_CAPTURE_HOT")) {
        if params.max_new < 2 || all_prompts.len() != 1 || Path::new(&path).exists() {
            return Err("Qwen4 capture requires a new path, one prompt and at least two generated tokens".into());
        }
    }

    // `--mind-reader auto`: a one-shot run reads the probes the server made for this checkpoint
    // and precision; it makes none itself
    cfg.probes_file = gaudium::engine::insight::calibrate::cached(
        None,
        &cfg,
        "they are calibrated by `gaudium --serve` when it loads the model",
    )
    .probes_file;
    if let Some(cards) = nc_cards {
        cfg.cards = Some(cards);
    }
    cfg.nemochonk_transport = nc_transport;
    let h6 = selection.h6.as_path();
    let engine = selection.target.load_kind(cfg.embed_mode, g4_check)?;
    gaudium::engine::option_support::check_direct_load(&cfg, engine)?;
    let has_nic = direct_nic.is_some()
        || q3_nic.is_some()
        || mg_nic.is_some()
        || g4_nic.is_some()
        || ik2_nic.is_some()
        || nc_nic.is_some();
    gaudium::engine::option_support::check_direct_nic(engine, has_nic)?;
    gaudium::engine::check_standalone_placement(&cfg, engine)?;
    // Check the destination before requesting the device. Publication after
    // generation is exclusive even if another writer arrives first.
    if let Some(p) = &score_rows_path {
        let parent = p.parent().filter(|dir| !dir.as_os_str().is_empty()).unwrap_or(Path::new("."));
        let metadata = std::fs::metadata(parent)
            .map_err(|e| format!("--score-rows {}: parent {}: {e}", p.display(), parent.display()))?;
        if !metadata.is_dir() {
            return Err(format!("--score-rows {}: parent {} is not a directory", p.display(), parent.display()));
        }
        match std::fs::symlink_metadata(p) {
            Ok(_) => return Err(format!("--score-rows {}: file already exists", p.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(format!("--score-rows {}: {e}", p.display())),
        }
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if selection.target.measures_scales() {
        gaudium::engine::first_scales::ensure(&cfg, h6, false)?;
    }
    // (a Direct engine reads edited weights from a folder of their own, which is there until the end)
    let (cfg, _edited) = if !nemo {
        gaudium::weight_patch::view::direct(&cfg, &Default::default(), None)?
    } else {
        (cfg, None)
    };
    let dfusion = df_options.map(|opts| {
        gaudium::dfusion::Runtime::open(opts, &cfg, true, tok.clone())
    }).transpose()?;
    // Stop requests (SIGINT/SIGTERM) end generation between synced launches, never mid-launch.
    gaudium::signals::install();
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let engine: Box<dyn GenEngine> = {
        let _ = (h6, q3_nic, g4_nic, mg_nic, ik2_nic, nc_nic);
        return Err("Direct requires Linux x86-64".into());
    };
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let engine: Box<dyn GenEngine> = match engine {
        DirectEngine::Gemma4Check => {
            if all_prompts.len() != 1 {
                return Err("--g4-direct-check runs one prompt".into());
            }
            return gaudium::engine::gemma4::direct::check(&cfg, h6, &all_prompts[0], params.max_new);
        }
        DirectEngine::Inkling2 => gaudium::engine::inkling2::direct::worker::load(&cfg, h6, ik2_nic.as_deref())?,
        DirectEngine::Gemma4 => gaudium::engine::gemma4::direct::load(&cfg, h6, g4_nic.as_deref())?,
        DirectEngine::MuseGlimmer => match mg_dflash2.as_deref() {
            Some(dir) => gaudium::engine::muse_glimmer::direct::load_spec(&cfg, h6, dir, mg_nic.as_deref())?,
            None => gaudium::engine::muse_glimmer::direct::load(&cfg, h6, mg_nic.as_deref())?,
        },
        DirectEngine::Qwen3 | DirectEngine::Qwen3Embed =>
            gaudium::engine::qwen3::direct::load(&cfg, h6, q3_nic.as_deref(), cfg.vision_max_patches > 0)?,
        DirectEngine::NemoChonk =>
            gaudium::engine::nemochonk::runtime::engine::open_live_with_nic(&cfg, h6, None, nc_nic.as_deref())?,
        DirectEngine::Qwen4 => load_qwen4(
            &cfg, h6, direct_options, save_readout.as_deref(), direct_nic.as_deref(),
        )?,
    };
    let score_rows = run_loaded_generation(engine, |engine| {
        if let Some(v) = vision_in {
            engine.set_request_images(v.images.clone())?;
        }
        engine.set_request_audio(audio_clips.clone())?;

        // `--sweep-draft-k`: every setting once per listed width (fixed), then with the width policy
        if sweep_draft_k {
            let widths: Vec<u64> = cfg.spec.as_ref().map_or(Vec::new(), |s| s.draft_k.clone());
            if widths.len() < 2 {
                return Err("--sweep-draft-k needs --spec with several --draft-k widths".into());
            }
            let base = std::mem::take(&mut settings);
            for p in base {
                for &k in &widths {
                    let mut fixed = p.clone();
                    fixed.spec_k = Some(k);
                    settings.push(fixed);
                }
                settings.push(p);
            }
        }
        let score_rows = score_rows_path
            .as_deref()
            .map(|p| {
                gaudium::logprobs::StagedRows::beside(p)
                    .map_err(|e| format!("--score-rows {}: {e}", p.display()))
            })
            .transpose()?;
        let multi = all_prompts.len() * settings.len() > 1 || width_sweep;
        let mut replies: Vec<Vec<i32>> = Vec::new();
        // `--compare-k0`: the K=0 stream of a (request, sampler setting); settings that differ only
        // in how drafts are drawn share it.
        type K0Key = (usize, u32, u64, u32, u32, u64, bool);
        let mut k0_streams: Vec<(K0Key, Vec<i32>)> = Vec::new();
        // one run per (request, sampler setting); `--width-sweep`: once per fixed verify width of
        // `--draft-k`, then once with the width policy
        let mut forced: Vec<Option<u64>> = Vec::new();
        if width_sweep {
            forced.extend(sweep_widths.iter().map(|&k| Some(k)));
        }
        forced.push(None);
        let runs: Vec<(usize, usize, Option<u64>)> = (0..all_prompts.len())
            .flat_map(|p| (0..settings.len()).map(move |s| (p, s)))
            .flat_map(|(p, s)| forced.iter().map(move |&f| (p, s, f)))
            .collect();
        for (prompt_idx, set_idx, force_k) in runs {
            let mut run_params = prompt_params(&settings[set_idx], prompt_idx);
            run_params.force_draft_k = force_k;
            if let Some(ids) = force_list.get(prompt_idx).and_then(|f| f.ids(&replies)) {
                run_params.max_new = ids.len() as u64;
                run_params.stop_on_eos = false;
                run_params.force_tokens = Some(ids.to_vec());
            }
            let (prompt_ids, params) = (&all_prompts[prompt_idx], &run_params);
            if width_sweep {
                match force_k {
                    Some(k) => eprintln!("[gaudium] width sweep: fixed verify width K={k}"),
                    None => eprintln!("[gaudium] width sweep: width policy"),
                }
            }
            if gaudium::signals::term_requested() {
                break;
            }
            if multi {
                eprintln!(
                    "[gaudium] request {prompt_idx}: prompt_tokens={} sampling: {}{}",
                    prompt_ids.len(),
                    sampling_label(params),
                    match params.spec_k {
                        Some(k) => format!(" | fixed draft width K={k}"),
                        None if sweep_draft_k => " | width policy".to_string(),
                        None => String::new(),
                    }
                );
            }
            // `--compare-k0`: the reference stream first, on the same engine's non-speculative path
            let k0_key: K0Key = (
                prompt_idx,
                params.temperature.max(0.0).to_bits(),
                params.top_k,
                params.top_p.to_bits(),
                params.min_p.to_bits(),
                if params.temperature > 0.0 {
                    params.seed
                } else {
                    0
                },
                params.sample_check,
            );
            let k0_known = k0_streams
                .iter()
                .find(|(k, _)| *k == k0_key)
                .map(|(_, v)| v.clone());
            // (a forced run is a K=0 run itself)
            let wants_k0 = compare_k0 && params.force_tokens.is_none();
            let k0_ref: Option<Vec<i32>> = if let Some(known) = k0_known.filter(|_| wants_k0) {
                Some(known)
            } else if wants_k0 {
                let mut p0 = params.clone();
                p0.non_speculative = true;
                // the reference is the plain K=0 loop, also for a non-speculative engine (whose
                // greedy requests otherwise decode enqueue-ahead)
                p0.k0_plain = true;
                if let Some(v) = &request_images[prompt_idx] {
                    engine.set_request_images(v.images.clone())?;
                }
                if prompt_idx == 0 {
                    engine.set_request_audio(audio_clips.clone())?;
                }
                // An engine that switches speculation per engine rather than per request (Gemma 4)
                // is switched around the reference run; the others honour `non_speculative`.
                let switched = engine.set_speculative(false).is_ok();
                let r0 = engine.generate_cancellable(
                    prompt_ids,
                    &p0,
                    Some(gaudium::signals::term_flag()),
                    &mut |_| {},
                );
                if switched {
                    engine.set_speculative(true)?;
                }
                let r0 = r0?;
                eprintln!(
                    "[gaudium] K=0 reference: {} | prefill {:.1} ms | decode: {} tok in {:.1} ms ({:.2} tok/s, {:.2} ms/step){}",
                    r0.method,
                    r0.ttft_ms,
                    r0.generated_tokens.len().saturating_sub(1),
                    r0.decode_ms,
                    r0.decode_tok_s,
                    r0.ms_per_step,
                    check_note(&r0),
                );
                if gaudium::signals::term_requested() {
                    break;
                }
                k0_streams.push((k0_key, r0.generated_tokens.clone()));
                Some(r0.generated_tokens)
            } else {
                None
            };
            // a request's images and clips: every run of it gets them again
            if let Some(v) = &request_images[prompt_idx] {
                engine.set_request_images(v.images.clone())?;
            }
            if prompt_idx == 0 {
                engine.set_request_audio(audio_clips.clone())?;
            }
            let mut decoder = StreamDecoder::new(&tok);
            let stdout = io::stdout();
            // step taps (`--context-radar`, `--tap-capture`): this run's readout tap
            let (mut tapped, mut insight_tap, nll_tap) = tapped_params(
                params, score_rows.as_ref().map(|staged| &staged.rows), dump_logprobs.unwrap_or(0),
            );
            // Direct manual steering runs on TPC without a NIC readout tap unless radar/probes/NIC were requested.
            let o = gaudium::nic::options::get();
            // NemoChonk only exchanges committed layers for an explicitly tapped request.
            if nemo && o.observatory && tapped.insight.is_none() {
                tapped.insight = Some(gaudium::nic::insight::InsightTap::new());
            }
            if o.asks_steer() && !o.radar && !o.asks_probes()
                && ((gemma && g4_nic.is_none())
                    || (muse && mg_nic.is_none())
                    || (q3 && q3_nic.is_none()))
            {
                tapped.insight = None;
                insight_tap = None;
            }
            let params = &tapped;
            let mut report = gaudium::dfusion::generate_request(
                dfusion.as_ref(),
                engine,
                prompt_ids,
                params,
                gaudium::dfusion::Request::new(
                    None,
                    request_images[prompt_idx].is_some() || (prompt_idx == 0 && !audio_clips.is_empty()),
                ),
                Some(gaudium::signals::term_flag()),
                &mut |id| {
                    if !tok.is_special(id) {
                        let chunk = decoder.push(id);
                        if !chunk.is_empty() {
                            let mut lock = stdout.lock();
                            let _ = lock.write_all(chunk.as_bytes());
                            let _ = lock.flush();
                        }
                    }
                },
            )?;
            check_scored_to_the_end(score_rows.is_some(), report.stopped_by_cancel)?;

            let tail = decoder.flush();
            if !tail.is_empty() {
                print!("{tail}");
            }
            println!();

            if dump_tokens {
                eprintln!("TOKENS: {:?}", report.generated_tokens);
            }
            if !force_list.is_empty() {
                replies.push(report.generated_tokens.clone());
            }
            if let Some(t) = &insight_tap {
                print_insight(t);
            }
            if let Some(forced) = &params.force_tokens {
                let prefix = teacher_prefix(forced, &report.generated_tokens)?;
                if score_rows.is_some() && prefix.len() != forced.len() {
                    return Err(format!(
                        "--score-rows: request {prompt_idx} emitted {} of {} requested reference tokens",
                        prefix.len(), forced.len(),
                    ));
                }
                if let (Some(tap), Some(_)) = (&nll_tap, dump_logprobs) {
                    let rows = tap.queue.lock().unwrap();
                    rows.iter().take(prefix.len()).enumerate().for_each(|(i, row)| eprintln!("{}", logprob_line(i, row)));
                }
                if report.teacher_nll_count == 0 {
                    if let Some(tap) = &nll_tap {
                        (report.teacher_nll_sum, report.teacher_nll_count) =
                            teacher_nll_from_logprobs(tap, prefix)?;
                    }
                } else if report.teacher_nll_count != prefix.len() as u64 {
                    return Err(format!(
                        "teacher forcing scored {} of {} reference tokens",
                        report.teacher_nll_count,
                        prefix.len()
                    ));
                }
                eprintln!(
                    "[gaudium] teacher-forced {} positions: {} disagree with greedy K=0",
                    prefix.len(),
                    report.forks.len()
                );
                if report.teacher_nll_count == 0 && nll_tap.is_none() {
                    eprintln!(
                        "[gaudium] teacher-forced NLL: not reported (only a greedy run with no penalty, \
                         bias or grammar reads the model's own distribution)"
                    );
                }
                if let Some(f) = &score_rows {
                    // TODO(rusty-bends-overhaul): the file holds one row per requested reference token, in order.
                    let rows = f.rows.finish(report.generated_tokens.len() as u64)
                        .map_err(|e| format!("--score-rows: {e}"))?;
                    eprintln!("[gaudium] --score-rows: {rows} rows");
                }
                if report.teacher_nll_count > 0 {
                    let mean_nll = report.teacher_nll_sum / report.teacher_nll_count as f64;
                    eprintln!(
                        "[gaudium] teacher-forced NLL: {:.6} | PPL: {:.6} ({} tokens, top-1 agree: {:.2}%)",
                        mean_nll,
                        mean_nll.exp(),
                        report.teacher_nll_count,
                        100.0 * (report.teacher_nll_count.saturating_sub(report.forks.len() as u64)) as f64
                            / report.teacher_nll_count as f64,
                    );
                }
                for f in &report.forks {
                    eprintln!(
                        "FORK @{}: engine {} (logit {:.4}) vs forced {} (logit {:.4}) gap {:.4}",
                        f.pos,
                        f.engine_token,
                        f.engine_logit,
                        f.forced_token,
                        f.forced_logit,
                        f.engine_logit - f.forced_logit
                    );
                }
            }
            eprintln!(
            "[gaudium] prefill: {} tok in {:.1} ms ({:.1} tok/s) | decode: {} tok in {:.1} ms ({:.2} tok/s, {:.2} ms/step) | eos={}",
            report.prompt_tokens,
            report.ttft_ms,
            report.prefill_tok_s,
            report.generated_tokens.len().saturating_sub(1),
            report.decode_ms,
            report.decode_tok_s,
            report.ms_per_step,
            report.stopped_by_eos
        );
            if report.ttft_recipe_ms >= 0.05 {
                eprintln!(
                    "[gaudium] prefill includes {:.1} ms loading / compiling recipes used for the first time in this process",
                    report.ttft_recipe_ms
                );
            }
            if !report.method.is_empty() {
                eprintln!(
                    "[gaudium] method: {} | launches: {} | tokens/launch: {:.3} | ms/launch: {:.2}{}{}",
                    report.method,
                    report.launches,
                    report.tokens_per_launch,
                    report.ms_per_step,
                    if report.drafted > 0 {
                        format!(
                            " | drafts accepted: {}/{} ({:.1}%)",
                            report.draft_accepted,
                            report.drafted,
                            100.0 * report.draft_accepted as f64 / report.drafted as f64
                        )
                    } else {
                        String::new()
                    },
                    if report.accept_per_pos.is_empty() {
                        String::new()
                    } else {
                        format!(
                            " | accept/pos: {}",
                            report
                                .accept_per_pos
                                .iter()
                                .map(|p| format!("{p:.2}"))
                                .collect::<Vec<_>>()
                                .join(" ")
                        )
                    }
                );
            }
            if report.sample_check_rows > 0 {
                eprintln!("[gaudium] sample-check:{}", check_note(&report));
            }
            if let Some(k0) = &k0_ref {
                let got = &report.generated_tokens;
                match k0.iter().zip(got.iter()).position(|(a, b)| a != b) {
                    None if k0.len() == got.len() => eprintln!(
                        "[gaudium] IDENTITY vs K=0 ({}): identical, {} tokens",
                        sampling_label(params),
                        got.len()
                    ),
                    None => eprintln!(
                        "[gaudium] IDENTITY vs K=0 ({}): LENGTH DIFFERS (K=0 {} tokens, speculative {}), common prefix identical",
                        sampling_label(params),
                        k0.len(),
                        got.len()
                    ),
                    Some(i) => {
                        eprintln!(
                            "[gaudium] IDENTITY vs K=0 ({}): FIRST DIVERGENCE at generated index {i}: K=0 {} vs speculative {} (of {} / {} tokens)",
                            sampling_label(params),
                            k0[i],
                            got[i],
                            k0.len(),
                            got.len()
                        );
                        // Margin trace of a greedy fork: the plain K=0 loop teacher-forced along the
                        // run's whole stream, which records both tokens' logits at every position
                        // where K=0 would have chosen otherwise (the first fork and any later one).
                        if params.temperature <= 0.0 && i > 0 {
                            let mut pt = params.clone();
                            pt.non_speculative = true;
                            pt.k0_plain = true;
                            pt.force_draft_k = None;
                            pt.max_new = got.len() as u64;
                            pt.stop_on_eos = false;
                            pt.force_tokens = Some(got.clone());
                            if let Some(v) = &request_images[prompt_idx] {
                                engine.set_request_images(v.images.clone())?;
                            }
                            if prompt_idx == 0 {
                                engine.set_request_audio(audio_clips.clone())?;
                            }
                            let rt = engine.generate_cancellable(
                                prompt_ids,
                                &pt,
                                Some(gaudium::signals::term_flag()),
                                &mut |_| {},
                            )?;
                            for f in &rt.forks {
                                eprintln!(
                                    "[gaudium] FORK TRACE at generated index {}: K=0 token {} logit {:.4} vs the run's token {} logit {:.4} (margin {:.4} BF16 logits)",
                                    f.pos,
                                    f.engine_token,
                                    f.engine_logit,
                                    f.forced_token,
                                    f.forced_logit,
                                    f.engine_logit - f.forced_logit,
                                );
                            }
                            if !rt.forks.iter().any(|f| f.pos == i) {
                                eprintln!(
                                    "[gaudium] FORK TRACE at generated index {i}: the teacher-forced K=0 pass agreed with the run's token"
                                );
                            }
                            if !gaudium::signals::term_requested() {
                                eprintln!(
                                    "[gaudium] FORK TRACE done: the run's {} tokens replayed on the K=0 loop, {} disagreement(s)",
                                    rt.generated_tokens.len(),
                                    rt.forks.len()
                                );
                            }
                        }
                    }
                }
            }
            if set_idx == 0 && prompt_idx == 0 && !audio_clips.is_empty() {
                if let Some(path) = dump_audio_emb.as_ref() {
                    let emb = engine.read_audio_embeddings()?;
                    std::fs::write(path, &emb)
                        .map_err(|e| format!("write --dump-audio-emb {path}: {e}"))?;
                    eprintln!("[gaudium] wrote {} bytes of audio embeddings to {path}", emb.len());
                }
            }
            // The vision report of each request with images (once, under its first sampler setting).
            if set_idx == 0 && request_images[prompt_idx].is_some() {
                if let Some(v) = engine.last_vision_report() {
                    eprintln!(
                        "{}",
                        gaudium::vision::cli::format_vision_report(&v, &report)
                    );
                }
                if let Some(path) = dump_vision_emb.as_ref().filter(|_| prompt_idx == 0) {
                    let emb = engine.read_vision_embeddings()?;
                    std::fs::write(path, &emb)
                        .map_err(|e| format!("write --dump-vision-emb {path}: {e}"))?;
                    eprintln!(
                        "[gaudium] wrote {} bytes of image embeddings to {path}",
                        emb.len()
                    );
                }
                engine.release_vision_embeddings();
            }
        }
        let cancelled = gaudium::vision::cli::run_extra_requests(
            engine,
            dfusion.as_ref(),
            vision_in.map(|v| v.images.as_slice()),
            &audio_clips,
            &all_prompts[0],
            &settings,
            repeat,
            after_ids.as_deref(),
            gaudium::signals::term_flag(),
        )?;
        check_scored_to_the_end(score_rows.is_some(), cancelled)?;
        if let Some(runtime) = &dfusion {
            runtime.finish_cli(engine)?;
            eprintln!("[DFusion] {}", runtime.status());
        }
        Ok(score_rows)
    })?;
    // TODO(rusty-bends-overhaul): publish complete reference rows only after a clean Direct close.
    if let (Some(staged), Some(path)) = (score_rows, score_rows_path) {
        check_scored_to_the_end(true, gaudium::signals::term_requested())?;
        staged.publish(&path).map_err(|e| format!("--score-rows {}: {e}", path.display()))?;
    }
    Ok(())
}

/// A run that writes `--score-rows` and was cancelled, in whichever request, publishes none.
// TODO(rusty-bends-overhaul): no score file appears once any request of its run was cancelled.
fn check_scored_to_the_end(scoring: bool, cancelled: bool) -> Result<(), String> {
    if scoring && cancelled {
        return Err("--score-rows: generation cancelled".into());
    }
    Ok(())
}

pub(super) fn run_loaded_generation<T>(
    engine: Box<dyn GenEngine>,
    generate: impl FnOnce(&mut dyn GenEngine) -> Result<T, String>,
) -> Result<T, String> {
    run_and_close(engine, |engine| engine.teardown_status(), |engine| generate(engine.as_mut()))
}

/// Runs `work` on a load and closes it, however the work ended. The output is returned only after a
/// clean close, and an error of the work stays first. `status`: where the load's drop tells its failure.
pub(super) fn run_and_close<E, T>(
    mut engine: E,
    status: impl FnOnce(&E) -> Option<Arc<Mutex<Option<String>>>>,
    work: impl FnOnce(&mut E) -> Result<T, String>,
) -> Result<T, String> {
    let done = work(&mut engine);
    // TODO(rusty-bends-overhaul): read teardown status only after the engine finishes dropping.
    let status = status(&engine);
    drop(engine);

    match (done, closed(status)) {
        // Some request errors already include the shutdown diagnostic, and some owners note both.
        (Err(error), Err(close)) if error.contains(&close) => Err(error),
        (Err(error), Err(close)) if close.contains(&error) => Err(close),
        (Err(error), Err(close)) => Err(format!("{error} (teardown: {close})")),
        (Err(error), Ok(())) => Err(error),
        (Ok(output), closed) => closed.map(|()| output),
    }
}

/// What the drop of a load left in its teardown status.
fn closed(status: Option<Arc<Mutex<Option<String>>>>) -> Result<(), String> {
    if let Some(status) = status {
        if let Some(err) = status
            .lock()
            .map_err(|_| "Direct-SCAL teardown status poisoned")?
            .take()
        {
            return Err(err);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{check_scored_to_the_end, run_loaded_generation};
    use gaudium::engine::{GenEngine, GenParams, GenReport};
    use gaudium::logprobs::{LogprobTap, StagedRows};
    use gaudium::model_spec::ModelSpec;
    use gaudium::sampler::SampleParams;
    use gaudium::vision::cli::run_extra_requests;
    use std::path::Path;
    use std::sync::{atomic::{AtomicBool, Ordering}, Arc, Mutex};

    struct ClosingEngine {
        status: Option<Arc<Mutex<Option<String>>>>,
        failure: Option<&'static str>,
    }

    impl GenEngine for ClosingEngine {
        fn spec(&self) -> &ModelSpec {
            unreachable!()
        }

        fn max_ctx(&self) -> u64 {
            unreachable!()
        }

        fn hbm_bytes(&self) -> [u64; 5] {
            unreachable!()
        }

        fn generate_cancellable(
            &mut self,
            _: &[i32],
            _: &GenParams,
            _: Option<&AtomicBool>,
            _: &mut dyn FnMut(i32),
        ) -> Result<GenReport, String> {
            Err("request failed".into())
        }

        fn teardown_status(&self) -> Option<Arc<Mutex<Option<String>>>> {
            self.status.clone()
        }
    }

    impl Drop for ClosingEngine {
        fn drop(&mut self) {
            if let Some(failure) = self.failure {
                *self.status.as_ref().unwrap().lock().unwrap() = Some(failure.into());
            }
        }
    }

    #[test]
    fn direct_close_returns_the_error_written_during_drop() {
        let failure = "Direct worker did not drain D2H";
        let engine = ClosingEngine { status: Some(Arc::default()), failure: Some(failure) };
        assert_eq!(run_loaded_generation(Box::new(engine), |_| Ok(())), Err(failure.into()));
    }

    #[test]
    fn failed_direct_requests_close_and_preserve_the_request_error_first() {
        for (failure, expected) in [
            (None, "request failed"),
            (Some("Direct worker did not drain D2H"), "request failed (teardown: Direct worker did not drain D2H)"),
        ] {
            let engine = ClosingEngine { status: Some(Arc::default()), failure };
            let result = run_loaded_generation(Box::new(engine), |engine| {
                engine.generate_cancellable(&[], &GenParams::default(), None, &mut |_| {})?;
                Ok(())
            });
            assert_eq!(result, Err(expected.into()));
        }
    }

    #[test]
    fn direct_close_does_not_repeat_a_diagnostic_in_the_request_error() {
        let failure = "Direct worker did not drain D2H";
        for error in [failure.to_owned(), format!("request failed (teardown: {failure})")] {
            let engine = ClosingEngine { status: Some(Arc::default()), failure: Some(failure) };
            assert_eq!(
                run_loaded_generation(Box::new(engine), |_| Err::<(), _>(error.clone())),
                Err(error)
            );
        }
    }

    /// An owner may note what ended the request together with its own close.
    #[test]
    fn direct_close_tells_a_request_error_that_its_status_holds_once() {
        for failure in ["request failed, Direct-SCAL close: lost", "request failed; then Direct Muse Glimmer close: lost"] {
            let engine = ClosingEngine { status: Some(Arc::default()), failure: Some(failure) };
            let result = run_loaded_generation(Box::new(engine), |_| Err::<(), _>("request failed".into()));
            assert_eq!(result, Err(failure.into()));
        }
    }

    #[test]
    fn direct_close_accepts_clean_and_absent_optional_status() {
        for status in [Some(Arc::default()), None] {
            let engine = ClosingEngine { status, failure: None };
            assert_eq!(run_loaded_generation(Box::new(engine), |_| Ok(())), Ok(()));
        }
    }

    #[test]
    fn direct_close_preserves_the_poisoned_status_diagnostic() {
        let status = Arc::new(Mutex::new(None));
        let _ = std::panic::catch_unwind(|| {
            let _guard = status.lock().unwrap();
            panic!("poison the teardown status");
        });
        let engine = ClosingEngine { status: Some(status), failure: None };
        assert_eq!(
            run_loaded_generation(Box::new(engine), |_| Ok(())),
            Err("Direct-SCAL teardown status poisoned".into())
        );
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum End { Whole, Cancelled, Signalled, Failed }

    /// What a follow-up got: its prompt, forced tokens, seed and whether it stops at EOS.
    type Asked = (Vec<i32>, Option<Vec<i32>>, u64, bool);

    /// Records the requests it gets. Request `at` ends as `end` says.
    struct FollowUps {
        asked: Arc<Mutex<Vec<Asked>>>,
        closed: Arc<AtomicBool>,
        cancel: Arc<AtomicBool>,
        at: usize,
        end: End,
    }

    impl GenEngine for FollowUps {
        fn spec(&self) -> &ModelSpec {
            unreachable!()
        }

        fn max_ctx(&self) -> u64 {
            unreachable!()
        }

        fn hbm_bytes(&self) -> [u64; 5] {
            unreachable!()
        }

        fn generate_cancellable(
            &mut self,
            prompt: &[i32],
            p: &GenParams,
            _: Option<&AtomicBool>,
            _: &mut dyn FnMut(i32),
        ) -> Result<GenReport, String> {
            assert!(p.logprobs.is_none(), "a follow-up is not scored");
            let mut asked = self.asked.lock().unwrap();
            let end = if asked.len() == self.at { self.end } else { End::Whole };
            asked.push((prompt.to_vec(), p.force_tokens.clone(), p.seed, p.stop_on_eos));
            match end {
                End::Failed => return Err("follow-up failed".into()),
                End::Signalled => self.cancel.store(true, Ordering::Relaxed),
                _ => {}
            }
            Ok(GenReport { stopped_by_cancel: end == End::Cancelled, ..GenReport::default() })
        }
    }

    impl Drop for FollowUps {
        fn drop(&mut self) {
            self.closed.store(true, Ordering::Relaxed);
        }
    }

    /// The end of a command whose first request (prompt 1 2) is done: `--repeat` and `--after-ids-file`
    /// (prompt 9), then the close and the score file. The one place that names the follow-up call.
    fn follow_up(
        settings: &[GenParams],
        (repeat, after): (usize, Option<&[i32]>),
        (at, end): (usize, End),
        scores: Option<&Path>,
    ) -> (Result<(), String>, Vec<Asked>) {
        let (asked, closed, cancel) = (Arc::default(), Arc::<AtomicBool>::default(), Arc::<AtomicBool>::default());
        let engine = FollowUps { asked: Arc::clone(&asked), closed: closed.clone(), cancel: cancel.clone(), at, end };
        let done = run_loaded_generation(Box::new(engine), |engine| {
            let staged = scores.map(|p| StagedRows::beside(p).unwrap());
            if let Some(staged) = &staged {
                let tap = LogprobTap { rows: Some(staged.rows.clone()), ..LogprobTap::new(0) };
                staged.rows.begin(1);
                tap.read_row(&[0, 0x3f80], &SampleParams::default().to_dev(2), 1);
                staged.rows.finish(1)?;
            }
            let cancelled = run_extra_requests(engine, None, None, &[], &[1, 2], settings, repeat, after, &cancel)?;
            check_scored_to_the_end(staged.is_some(), cancelled)?;
            Ok(staged)
        })
        .and_then(|staged| {
            let Some(staged) = staged else { return Ok(()) };
            check_scored_to_the_end(true, cancel.load(Ordering::Relaxed))?;
            staged.publish(scores.unwrap())
        });
        assert!(closed.load(Ordering::Relaxed), "the engine closes however the follow-ups end");
        let asked = asked.lock().unwrap().clone();
        (done, asked)
    }

    fn setting(force: Option<&[i32]>, seed: u64) -> GenParams {
        GenParams { force_tokens: force.map(<[i32]>::to_vec), seed, stop_on_eos: true, ..GenParams::default() }
    }

    #[test]
    fn follow_ups_of_a_forced_or_a_free_request_generate_freely() {
        let (repeated, after) = (vec![1, 2], vec![9]);
        for force in [Some(&[7, 6][..]), Some(&[]), None] {
            let settings = [setting(force, 5), setting(force, 8)];
            let (done, asked) = follow_up(&settings, (3, Some(&[9])), (0, End::Whole), None);
            assert_eq!(done, Ok(()));
            // the first setting for the repeats, every setting for the request after them
            assert_eq!(asked, [
                (repeated.clone(), None, 5, true),
                (repeated.clone(), None, 5, true),
                (after.clone(), None, 5, true),
                (after.clone(), None, 8, true),
            ], "{force:?}");
            assert_eq!(settings[0].force_tokens.as_deref(), force, "the first request keeps its reference");
        }
        assert_eq!(follow_up(&[setting(Some(&[7]), 5)], (1, None), (0, End::Whole), None), (Ok(()), vec![]));
    }

    #[test]
    fn a_follow_up_that_is_cancelled_or_fails_ends_the_run_without_a_score_file() {
        let dir = std::env::temp_dir().join(format!("gaudium-follow-ups-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let scores = dir.join("rows.bin");
        let files = || std::fs::read_dir(&dir).unwrap().count();
        let settings = [setting(Some(&[1]), 5), setting(Some(&[1]), 8)];
        // two repeats, then one request per setting: each of the four ends the run in turn
        let all = (3, Some(&[9][..]));
        for at in 0..4 {
            for (end, why) in [
                (End::Cancelled, "--score-rows: generation cancelled"),
                (End::Signalled, "--score-rows: generation cancelled"),
                (End::Failed, "follow-up failed"),
            ] {
                let (done, asked) = follow_up(&settings, all, (at, end), Some(&scores));
                assert_eq!((done, asked.len(), files()), (Err(why.into()), at + 1, 0), "{end:?} at {at}");
                // without a score file a cancelled run ends early and well, as it does in the first request
                let (done, asked) = follow_up(&settings, all, (at, end), None);
                assert_eq!((done.is_ok(), asked.len()), (end != End::Failed, at + 1), "{end:?} at {at}");
            }
        }
        let (done, asked) = follow_up(&settings, all, (0, End::Whole), Some(&scores));
        assert_eq!((done, asked.len(), files()), (Ok(()), 4, 1));
        assert_eq!(std::fs::read(&scores).unwrap(), [0, 0, 0x80, 0x3f], "the forced row alone");
        std::fs::remove_dir_all(dir).unwrap();
    }
}

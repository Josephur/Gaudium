//! `--serve` CLI argument parser and server configuration builder.

use std::env;
use std::path::PathBuf;

use gaudium::engine::fp8_graph::WeightPrecision;
use gaudium::engine::qwen3::KV_CHUNK;
use gaudium::server::{
    parse_model_arg, run_server, ModelRunOptions, ProxyOptions, ServerConfig,
};

use super::options::{parse_amount, parse_switch, MAX_PREFIX_SLOTS};

pub(super) fn run_serve(args: &[String], turn: &mut super::turn::Turn) -> Result<(), String> {
    let mut direct = super::direct::DirectArgs::default();
    let mut retired: Option<&'static str> = None;
    let mut direct_nic = None;
    let mut q3_nic: Option<PathBuf> = None;
    // One staged profile for every Direct backend on the stock compute firmware.
    let mut stock_nic: Option<PathBuf> = None;
    let mut direct_reader = None;
    let mut direct_plan = None;
    let mut server_cards: Option<String> = None;
    let mut server_nc_transport = gaudium::engine::nemochonk::cards::transport::TransportConfig::default();
    let mut df_args = gaudium::dfusion::Arguments::default();
    let mut serve_flags = Vec::new();
    let mut host = env::var("GAUDIUM_SERVE_HOST").unwrap_or_else(|_| "0.0.0.0".to_string());
    let mut port: u16 = env::var("GAUDIUM_SERVE_PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8090);
    let mut models = Vec::new();
    let mut kernels_dir: Option<PathBuf> = env::var_os("GAUDIUM_KERNELS").map(PathBuf::from);
    let mut ui_dir: Option<PathBuf> = env::var_os("GAUDIUM_UI_DIR").map(PathBuf::from);
    let mut max_ctx = KV_CHUNK;
    let mut cache_dir: Option<PathBuf> = None;
    let mut no_cache = false;
    let mut lazy = false;
    let mut turn_prefill = false;
    let mut mock_engine = false;
    let mut mock_speed: Option<f64> = None;
    let mut idle_park_secs = 300u64;
    let mut idle_park_given = false;
    let mut card_queue_tool: Option<PathBuf> = None;
    let mut card_queue_dir: Option<PathBuf> = None;
    let mut card_owner: Option<String> = None;
    let mut card_lease = gaudium::server::CardQueueConfig::DEFAULT_LEASE_MIN;
    let mut card_lane = gaudium::server::CardLane::User;
    let mut idle_yield = gaudium::server::CardQueueConfig::DEFAULT_YIELD_S;
    let mut idle_release = gaudium::server::CardQueueConfig::DEFAULT_RELEASE_S;
    let mut card_fair_wait = gaudium::server::CardQueueConfig::DEFAULT_FAIR_WAIT_S;
    let mut card_fair_pause = gaudium::server::CardQueueConfig::DEFAULT_FAIR_PAUSE_S;
    let mut card_fair_max_wait = gaudium::server::CardQueueConfig::DEFAULT_MAX_WAIT_S;
    let mut card_telemetry: Option<String> = None;
    let mut card_telemetry_device: Option<u32> = None;
    // the card-queue settings file: flag, then env, then `queue.conf` in the card-lock state directory
    let mut queue_config: Option<PathBuf> = env::var_os("GAUDIUM_QUEUE_CONFIG")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
        .or_else(|| {
            env::var_os("GAUDI_LIVE_DIR")
                .map(PathBuf::from)
                .and_then(|d| d.parent().map(|p| p.join("queue.conf")))
        });
    let mut api_key: Option<String> = env::var("GAUDIUM_API_KEY").ok().filter(|s| !s.is_empty());
    let mut a2ui =
        env::var("GAUDIUM_A2UI").is_ok_and(|v| matches!(v.as_str(), "1" | "true" | "on"));
    let mut a2ui_prompt: Option<PathBuf> = env::var_os("GAUDIUM_A2UI_PROMPT")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let mut ghost_drafts = false;
    let mut verbose = false;
    let mut debug_endpoints = false;
    let mut xray = false;
    let mut files_dir: Option<PathBuf> = None;
    let mut batch_dir: Option<PathBuf> = None;
    let mut batch_quota_gb: Option<f64> = None;
    let mut batch_max_requests: Option<u64> = None;
    let mut batch_max_mb: Option<f64> = None;
    let mut batch_keep_days: Option<u64> = None;
    let mut files_quota_gb: Option<f64> = None;
    let mut files_max_mb: Option<f64> = None;
    let mut files_max_count: Option<u64> = None;
    let mut files_max_uploads: Option<u64> = None;
    let mut files_min_rate_kb: Option<u64> = None;
    let mut mcp_proxy = ProxyOptions::default();
    let mut pdf = gaudium::pdf::Limits::default();
    let mut tls_cert: Option<PathBuf> = None;
    let mut tls_key: Option<PathBuf> = None;
    let mut tls_http = gaudium::core::listener::PlainHttpMode::LsHttpRedirect;
    let mut hsts_max_age: Option<u64> = None;
    let mut http_head = gaudium::server::HeadLimits::default();
    let mut per_model: Vec<(String, ModelRunOptions)> = Vec::new();
    let mut draft_k: Vec<u64> = Vec::new();
    let mut draft_tokens = None;
    let mut vision = true;
    let mut vision_max_patches = gaudium::server::DEFAULT_VISION_MAX_PATCHES;
    let mut vision_max_tokens = gaudium::server::DEFAULT_VISION_MAX_TOKENS;
    let mut vision_host = false;
    let mut vision_host_mb = 0u64;
    let mut audio_max_tokens = gaudium::server::DEFAULT_AUDIO_MAX_TOKENS;
    let mut vdec = gaudium::media::VdecConfig::default();
    let mut loop_guard = gaudium::server::loop_guard::Config::default();
    let mut prefix_slots = gaudium::engine::qwen3::prefix_cache::DEFAULT_SLOTS;
    let mut prefix_cache_asked = false;
    let mut draft_step = gaudium::engine::step_opts::StepOpts::from_env();
    let mut ple_tier = None;
    let mut cache_ram_bytes: Option<u64> = None;
    let mut response_store = gaudium::server::ResponseStoreLimits::default();
    let mut parallel = 1u64;
    let mut embed_batch = gaudium::engine::embed::DEFAULT_EMBED_BATCH;
    let mut pooling: Option<gaudium::model_spec::PoolingType> = None;
    let mut embeddings = false;
    let mut switch_hold_secs = 0u64;
    let mut exit_on_card_fault = None;
    let mut stop_limit = None;
    let mut max_choices = gaudium::server::DEFAULT_MAX_CHOICES;
    let mut profile: Vec<gaudium::profiler::ProfileWindow> = Vec::new();
    // `<id>=<path>` options are collected per served model id.
    fn model_opt<'a>(
        per_model: &'a mut Vec<(String, ModelRunOptions)>,
        raw: &str,
        flag: &str,
    ) -> Result<(&'a mut ModelRunOptions, PathBuf), String> {
        let (id, path) = raw
            .split_once('=')
            .filter(|(id, path)| !id.is_empty() && !path.is_empty())
            .ok_or_else(|| format!("{flag} expects <model id>=<path>, got '{raw}'"))?;
        let idx = match per_model.iter().position(|(k, _)| k == id) {
            Some(i) => i,
            None => {
                per_model.push((id.to_string(), ModelRunOptions::default()));
                per_model.len() - 1
            }
        };
        Ok((&mut per_model[idx].1, PathBuf::from(path)))
    }

    let mut options = super::arguments::Arguments::new(args, turn.explicit_task());
    while let Some((flag, i)) = options.next() {
        if turn.reads(args, i) {
            return Ok(());
        }
        if flag.starts_with("--dfusion-") {
            df_args.set(flag, options.value()?)?;
            continue;
        }
        if direct.read(&mut options, flag, true)? {
            if flag != "--h6" {
                serve_flags.push(flag);
            }
            continue;
        }
        serve_flags.push(flag);
        match flag {
            "--help" | "-h" => {}
            "--serve" => {}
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
            "--cards" => {
                let raw = options.scoped_value()?;
                if let Some((id, list)) = raw.split_once('=') {
                    let idx = match per_model.iter().position(|(k, _)| k == id) {
                        Some(j) => j,
                        None => {
                            per_model.push((id.to_string(), ModelRunOptions::default()));
                            per_model.len() - 1
                        }
                    };
                    per_model[idx].1.cards = Some(list.to_string());
                } else {
                    server_cards = Some(raw);
                }
            }
            "--nemochonk-transport" => {
                server_nc_transport.kind = gaudium::engine::nemochonk::cards::transport::TransportKind::parse(
                    &options.value()?,
                )?;
            }
            "--nemochonk-net-fw" => server_nc_transport.allow_network_firmware = true,
            "--nemochonk-verify-transport" => server_nc_transport.verify_integrity = true,
            "--q4-direct-nic" | "--q4-direct-plan" | "--q4-direct-g2r1" => {
                let slot = match flag {
                    "--q4-direct-nic" => &mut direct_nic,
                    "--q4-direct-plan" => &mut direct_plan,
                    _ => &mut direct_reader,
                };
                if slot.replace(options.value()?).is_some() {
                    return Err(format!("duplicate {flag}"));
                }
            }
            "--draft-model" => {
                let raw = options.scoped_value()?;
                let (opts, path) = model_opt(&mut per_model, &raw, "--draft-model")?;
                if path.as_os_str() == "mtp" {
                    opts.own_mtp = true;
                } else {
                    opts.draft_model = Some(path);
                }
            }
            "--draft-beside" => {
                let raw = options.scoped_value()?;
                let (opts, path) = model_opt(&mut per_model, &raw, "--draft-beside")?;
                opts.draft_beside = Some(path);
            }
            "--moe-form" => {
                let raw = options.scoped_value()?;
                let (opts, form) = model_opt(&mut per_model, &raw, "--moe-form")?;
                opts.moe_form = Some(match form.to_str() {
                    Some("auto") => gaudium::decisions::IkMoeForm::IkMoeAuto,
                    Some("routed") => gaudium::decisions::IkMoeForm::IkMoeRouted,
                    Some("dense") => gaudium::decisions::IkMoeForm::IkMoeDense,
                    _ => {
                        return Err(format!(
                            "--moe-form expects <model id>=auto|dense|routed, got '{raw}'"
                        ))
                    }
                });
            }
            "--draft-fp8" => {
                let raw = options.scoped_value()?;
                let (opts, v) = model_opt(&mut per_model, &raw, "--draft-fp8")?;
                opts.draft_fp8 = Some(parse_switch(&v.to_string_lossy(), "--draft-fp8 <model id>=")?);
            }
            "--draft-head" => {
                let raw = options.scoped_value()?;
                let (opts, v) = model_opt(&mut per_model, &raw, "--draft-head")?;
                opts.draft_head = Some(gaudium::engine::step_opts::DraftHead::parse(&v.to_string_lossy())
                    .ok_or("--draft-head expects <model id>=bf16|fp8|fp8-groups")?);
            }
            "--moe-lanes" => {
                let raw = options.scoped_value()?;
                let (opts, v) = model_opt(&mut per_model, &raw, "--moe-lanes")?;
                opts.moe_lanes = match v.to_str() {
                    Some("on") => true,
                    Some("off") => false,
                    _ => return Err(format!("--moe-lanes expects <model id>=on|off, got '{raw}'")),
                };
            }
            "--moe-cache-mb" | "--moe-cache-host-mb" => {
                let raw = options.scoped_value()?;
                let (opts, mb) = model_opt(&mut per_model, &raw, flag)?;
                let mb: u64 = mb
                    .to_str()
                    .and_then(|v| v.parse().ok())
                    .ok_or_else(|| format!("{flag} expects <model id>=<MiB>, got '{raw}'"))?;
                if flag == "--moe-cache-mb" {
                    opts.moe_cache_mb = mb;
                } else {
                    opts.moe_cache_host_mb = mb;
                }
            }
            "--moe-cache-tier" => {
                let raw = options.scoped_value()?;
                let (opts, t) = model_opt(&mut per_model, &raw, "--moe-cache-tier")?;
                opts.moe_cache_tier = t.to_str().unwrap_or_default().parse()?;
            }
            "--precision" => {
                let raw = options.scoped_value()?;
                let (opts, p) = model_opt(&mut per_model, &raw, "--precision")?;
                opts.precision = Some(WeightPrecision::named(&p.to_string_lossy()).map_err(|e| format!("{raw}: {e}"))?);
            }
            option @ ("--experts" | "--dense" | "--recurrent" | "--attention" | "--latent" | "--draft-experts") => {
                let raw = options.scoped_value()?;
                let (opts, word) = model_opt(&mut per_model, &raw, option)?;
                opts.parts.set(option, &word.to_string_lossy())?;
            }
            "--lm-head" => {
                let raw = options.scoped_value()?;
                let (opts, p) = model_opt(&mut per_model, &raw, "--lm-head")?;
                opts.lm_head = Some(
                    p.to_str()
                        .and_then(gaudium::engine::lm_head::LmHeadPrecision::parse)
                        .ok_or_else(|| {
                            format!("--lm-head expects <model id>=bf16|fp8, got '{raw}'")
                        })?,
                );
            }
            "--model-ctx" => {
                let raw = options.scoped_value()?;
                let (opts, n) = model_opt(&mut per_model, &raw, "--model-ctx")?;
                opts.max_ctx = Some(
                    n.to_str()
                        .and_then(|s| s.parse::<u64>().ok())
                        .filter(|&n| n > 0)
                        .ok_or_else(|| {
                            format!("--model-ctx expects <model id>=<tokens>, got '{raw}'")
                        })?,
                );
            }
            "--embeddings" => embeddings = true,
            "--embed-batch" => {
                let raw = options.scoped_value()?;
                if raw.contains('=') {
                    let (opts, v) = model_opt(&mut per_model, &raw, "--embed-batch")?;
                    let n = v
                        .to_str()
                        .and_then(|s| s.parse::<u64>().ok())
                        .filter(|&n| n > 0)
                        .ok_or_else(|| {
                            format!("--embed-batch expects <N> or <id>=<N>, got '{raw}'")
                        })?;
                    opts.embed_batch = Some(gaudium::engine::embed::normalize_embed_batch(n)?);
                } else {
                    let n = raw
                        .parse::<u64>()
                        .ok()
                        .filter(|&n| n > 0)
                        .ok_or_else(|| format!("invalid --embed-batch '{raw}'"))?;
                    embed_batch = gaudium::engine::embed::normalize_embed_batch(n)?;
                }
            }
            "--pooling" => {
                let raw = options.scoped_value()?;
                if raw.contains('=') {
                    let (opts, v) = model_opt(&mut per_model, &raw, "--pooling")?;
                    let p = v.to_str().unwrap_or("");
                    opts.pooling = Some(
                        gaudium::model_spec::PoolingType::parse(p).ok_or_else(|| {
                            format!("--pooling expects last|mean|cls or <id>=last|mean|cls, got '{raw}'")
                        })?,
                    );
                } else {
                    pooling = Some(
                        gaudium::model_spec::PoolingType::parse(&raw).ok_or_else(|| {
                            format!("invalid --pooling '{raw}' (last, mean, cls)")
                        })?,
                    );
                }
            }
            "--effort-levels" => {
                let raw = options.scoped_value()?;
                let (opts, list) = model_opt(&mut per_model, &raw, "--effort-levels")?;
                opts.effort_levels = Some(
                    gaudium::core::effort::EffortLevels::parse(list.to_str().unwrap_or(""))
                        .map_err(|e| format!("--effort-levels: {e}"))?,
                );
            }
            "--no-vision" => vision = false,
            "--vision-max-patches" => {
                let s = options.value()?;
                vision_max_patches = s
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| format!("invalid --vision-max-patches '{s}'"))?;
            }
            "--vision-max-tokens" => {
                let s = options.value()?;
                vision_max_tokens = s
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| format!("invalid --vision-max-tokens '{s}'"))?;
            }
            "--audio-max-tokens" => {
                let s = options.value()?;
                audio_max_tokens = s
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| n <= gaudium::engine::gemma4::audio::MAX_REQUEST_TOKENS)
                    .ok_or_else(|| format!("invalid --audio-max-tokens '{s}' (0 to 16777216)"))?;
            }
            "--vision-host" => vision_host = true,
            "--vision-host-mb" => {
                let s = options.value()?;
                vision_host_mb = s
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --vision-host-mb '{s}'"))?;
            }
            "--ple-tier" => ple_tier = Some(options.value()?.parse()?),
            "--model-ple-tier" => {
                let raw = options.scoped_value()?;
                let (opts, spec) = model_opt(&mut per_model, &raw, "--model-ple-tier")?;
                opts.ple_tier = Some(spec.to_str().ok_or("invalid PLE storage spec")?.parse()?);
            }
            "--model-vision" => {
                let raw = options.scoped_value()?;
                let (opts, v) = model_opt(&mut per_model, &raw, "--model-vision")?;
                match v.to_str() {
                    Some("off") => {
                        opts.vision_patches = Some(0);
                        opts.vision_device = None;
                    }
                    Some("host") => {
                        opts.vision_device = Some(gaudium::decisions::VisDevice::VisHost);
                        opts.vision_patches = None;
                    }
                    Some(s) if s.starts_with("host:") => {
                        let n = s[5..]
                            .parse::<u64>()
                            .ok()
                            .filter(|&n| n > 0)
                            .ok_or_else(|| {
                                format!(
                                    "--model-vision expects <model id>=<patches>|off|host[:<patches>], got '{raw}'"
                                )
                            })?;
                        opts.vision_device = Some(gaudium::decisions::VisDevice::VisHost);
                        opts.vision_patches = Some(n);
                    }
                    other => {
                        let n = other
                            .and_then(|s| s.parse::<u64>().ok())
                            .filter(|&n| n > 0)
                            .ok_or_else(|| {
                                format!(
                                    "--model-vision expects <model id>=<patches>|off|host[:<patches>], got '{raw}'"
                                )
                            })?;
                        opts.vision_device = Some(gaudium::decisions::VisDevice::VisCard);
                        opts.vision_patches = Some(n);
                    }
                }
            }
            "--vdec" => {
                let s = options.value()?;
                vdec.mode = gaudium::media::parse_vdec_mode(&s)?;
            }
            "--vdec-cpu-hevc" => vdec.cpu_hevc = true,
            "--vdec-pool" => {
                let s = options.value()?;
                vdec.pool_bytes = gaudium::media::parse_vdec_pool_size(&s)?;
            }
            "--vdec-split" => {
                options.repeatable();
                let _ = options.optional_text();
                retired.get_or_insert(super::direct::RETIRED_VDEC_SPLIT);
            }
            "--fp8-act" => {
                let raw = options.scoped_value()?;
                let (opts, path) = model_opt(&mut per_model, &raw, "--fp8-act")?;
                opts.fp8_act = Some(path);
            }
            "--fp8-cache" => {
                let raw = options.scoped_value()?;
                let (opts, path) = model_opt(&mut per_model, &raw, "--fp8-cache")?;
                opts.fp8_cache = Some(path);
            }
            "--kv-cache" => {
                let raw = options.scoped_value()?;
                let (opts, d) = model_opt(&mut per_model, &raw, "--kv-cache")?;
                let (kv_dtype, values) = d
                    .to_str()
                    .and_then(gaudium::core::kv_cache::parse_kv_cache)
                    .ok_or_else(|| format!("--kv-cache expects <model id>=bf16|bf16-fp8|fp8|k8v4, got '{raw}'"))?;
                (opts.kv_dtype, opts.kv_fp8_values) = (Some(kv_dtype), values);
            }
            "--indexer-cache" => {
                let raw = options.scoped_value()?;
                let (opts, d) = model_opt(&mut per_model, &raw, "--indexer-cache")?;
                let parsed = match d.to_str() {
                    Some("fp8") => gaudium::decisions::KvDtype::KvFp8,
                    Some("bf16") => gaudium::decisions::KvDtype::KvBf16,
                    _ => {
                        return Err(format!(
                            "--indexer-cache expects <model id>=fp8|bf16, got '{raw}'"
                        ))
                    }
                };
                opts.indexer_kv_dtype = Some(parsed);
            }
            "--kv-scales" => {
                let raw = options.scoped_value()?;
                let (opts, path) = model_opt(&mut per_model, &raw, "--kv-scales")?;
                opts.kv_scales = Some(path);
            }
            "--rope-scaling" => {
                let raw = options.scoped_value()?;
                let (opts, s) = model_opt(&mut per_model, &raw, "--rope-scaling")?;
                opts.rope_scaling = gaudium::engine::rope::RopeScaling::parse(&s.to_string_lossy())?;
            }
            "--draft-k" => {
                draft_k = options.value()?
                    .split(',')
                    .map(|s| s.trim().parse::<u64>())
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| "invalid --draft-k".to_string())?;
            }
            // the default number of draft tokens, of one model or of all
            "--draft-tokens" => {
                use gaudium::engine::shared::spec::DraftTokens;
                let raw = options.scoped_value()?;
                let read = |s: &str| DraftTokens::parse(s).map_err(|e| format!("--draft-tokens: {e}"));
                if raw.contains('=') {
                    let (opts, n) = model_opt(&mut per_model, &raw, "--draft-tokens")?;
                    opts.draft_tokens = Some(read(&n.to_string_lossy())?);
                } else {
                    draft_tokens = Some(read(&raw)?);
                }
            }
            // one model's own lookup rows
            "--draft-lookup" if options.peek_value().is_some_and(|v| v.contains('=')) => {
                let raw = options.scoped_value()?;
                let (opts, rows) = model_opt(&mut per_model, &raw, "--draft-lookup")?;
                let mut own = gaudium::engine::step_opts::StepOpts::default();
                own.set_draft_option("--draft-lookup", &rows.to_string_lossy())?;
                opts.draft_lookup = own.draft_lookup;
            }
            // the DSpine draft options (experiments): every DSpine model takes those it can
            f @ ("--draft-gate"
            | "--draft-gate-cut"
            | "--draft-block"
            | "--draft-lookup"
            | "--draft-lookup-match"
            | "--draft-lookup-branch"
            | "--draft-lookup-branch-min"
            | "--draft-lookup-branch-low"
            | "--draft-full-rows"
            | "--draft-share-scratch") => {
                let v = options.value()?;
                draft_step.set_draft_option(f, &v)?;
            }
            "--host" => host = options.value()?,
            "--port" => {
                let s = options.value()?;
                port = s.parse().map_err(|_| format!("invalid --port '{s}'"))?;
            }
            "--model" => {
                let s = options.value()?;
                if turn.explicit_task() && (s.is_empty() || s.split_once('=').is_some_and(|(id, path)| id.is_empty() || path.is_empty())) {
                    return Err("--model expects <dir> or <id>=<dir>".into());
                }
                let model = parse_model_arg(&s);
                options.scope(&model.id);
                models.push(model);
            }
            "--kernels" => kernels_dir = Some(options.path()?),
            "--ui-dir" => ui_dir = Some(options.path()?),
            "--max-ctx" => {
                let s = options.value()?;
                max_ctx = s.parse().map_err(|_| format!("invalid --max-ctx '{s}'"))?;
            }
            "--cache-dir" => cache_dir = Some(options.path()?),
            "--no-cache" => no_cache = true,
            "--cache-max-gb" | "--cache-keep-days" | "--cache-trim-every" => {
                options.repeatable();
                let _ = options.optional_text();
                retired.get_or_insert(super::direct::RETIRED_CACHE_TRIM);
            }
            "--profile-steps" => {
                options.repeatable();
                profile.push(gaudium::profiler::ProfileWindow::parse(&options.value()?)?)
            }
            "--lazy" => lazy = true,
            "--turn-prefill" => turn_prefill = true,
            "--loop-guard" => {
                let s = options.value()?;
                loop_guard = gaudium::server::loop_guard::Config::parse_flag(&s)?;
            }
            "--mock-engine" => mock_engine = true,
            "--mock-speed" => {
                let s = options.value()?;
                mock_speed = Some(gaudium::engine::mock::parse_speed(&s)?);
            }
            "--build-cache" => {
                options.repeatable();
                retired.get_or_insert(super::direct::RETIRED_BUILD_CACHE);
            }
            "--prepare-recipes" => {
                options.repeatable();
                let _ = options.optional_text();
                retired.get_or_insert(super::direct::RETIRED_PREPARE_RECIPES);
            }
            "--build-cache-only" => {
                options.repeatable();
                let _ = options.optional_text();
                retired.get_or_insert(super::direct::RETIRED_BUILD_CACHE_ONLY);
            }
            "--idle-park" => {
                let s = options.value()?;
                idle_park_secs = s
                    .parse()
                    .map_err(|_| format!("invalid --idle-park '{s}'"))?;
                idle_park_given = true;
            }
            "--exit-on-card-fault" => exit_on_card_fault = Some(options.path()?),
            "--stop-limit" => {
                super::options::note_stop_limit(&mut stop_limit, &options.value()?)?;
            }
            "--switch-hold" => {
                let raw = options.scoped_value()?;
                let max = gaudium::server::MAX_SWITCH_HOLD_SECS;
                if raw.contains('=') {
                    let (opts, v) = model_opt(&mut per_model, &raw, "--switch-hold")?;
                    let secs = v
                        .to_str()
                        .and_then(|s| s.parse::<u64>().ok())
                        .filter(|&n| n <= max)
                        .ok_or_else(|| {
                            format!("--switch-hold expects <secs> or <id>=<secs> (0..={max}), got '{raw}'")
                        })?;
                    opts.switch_hold_secs = Some(secs);
                } else {
                    switch_hold_secs = raw
                        .parse::<u64>()
                        .ok()
                        .filter(|&n| n <= max)
                        .ok_or_else(|| {
                            format!("--switch-hold expects <secs> or <id>=<secs> (0..={max}), got '{raw}'")
                        })?;
                }
            }
            "--card-queue" => {
                card_queue_tool = Some(options.path()?)
            }
            "--card-queue-dir" => {
                card_queue_dir = Some(options.path()?)
            }
            "--card-owner" => card_owner = Some(options.value()?),
            "--card-lane" => {
                card_lane = gaudium::server::CardLane::parse(&options.value()?)?
            }
            f @ ("--card-lease" | "--idle-yield" | "--idle-release" | "--card-fair-wait"
            | "--card-fair-pause" | "--card-fair-max-wait") => {
                let s = options.value()?;
                let v: u64 = s.parse().map_err(|_| format!("invalid {f} '{s}'"))?;
                match f {
                    "--card-lease" if v == 0 => {
                        return Err("--card-lease must be at least 1 minute".into())
                    }
                    "--card-lease" => card_lease = v,
                    "--idle-yield" => idle_yield = v,
                    "--idle-release" => idle_release = v,
                    "--card-fair-wait" => card_fair_wait = v,
                    "--card-fair-max-wait" => card_fair_max_wait = v,
                    _ => card_fair_pause = v,
                }
            }
            "--card-telemetry" => card_telemetry = Some(options.value()?),
            "--card-telemetry-device" => {
                let s = options.value()?;
                card_telemetry_device = Some(
                    s.parse().map_err(|_| format!("invalid --card-telemetry-device '{s}'"))?,
                );
            }
            "--prefix-cache" => {
                let s = options.value()?;
                prefix_slots = s
                    .parse()
                    .ok()
                    .filter(|&n| gaudium::decisions::ln_prefix_arg_ok(n, MAX_PREFIX_SLOTS))
                    .ok_or_else(|| {
                        format!("invalid --prefix-cache '{s}' (0..={MAX_PREFIX_SLOTS} positions)")
                    })?;
                prefix_cache_asked = true;
            }
            "--parallel" => {
                let s = options.scoped_value()?;
                if s.contains('=') {
                    let (opts, n) = model_opt(&mut per_model, &s, "--parallel")?;
                    opts.parallel = Some(
                        n.to_str()
                            .and_then(|v| v.parse::<u64>().ok())
                            .filter(|&n| n >= 1)
                            .ok_or_else(|| {
                                format!("--parallel expects <model id>=<N>=1.., got '{s}'")
                            })?,
                    );
                } else {
                    parallel = s
                        .parse()
                        .ok()
                        .filter(|&n| n >= 1)
                        .ok_or_else(|| {
                            format!("invalid --parallel '{s}' (positive slot count, or <id>=<N>)")
                        })?;
                }
            }
            "--max-choices" => {
                let s = options.value()?;
                max_choices = s
                    .parse()
                    .ok()
                    .filter(|&n| gaudium::decisions::ch_n_ok(n, gaudium::server::MAX_CHOICES))
                    .ok_or_else(|| {
                        format!(
                            "invalid --max-choices '{s}' (1 to {} choices)",
                            gaudium::server::MAX_CHOICES
                        )
                    })?;
            }
            "--cache-ram" => {
                // GiB, whole or decimal ("8", "0.5"); 0 turns the host tier off
                let s = options.value()?;
                let gib: f64 = s
                    .parse()
                    .ok()
                    .filter(|g: &f64| g.is_finite() && *g >= 0.0)
                    .ok_or_else(|| format!("invalid --cache-ram '{s}' (GiB, 0 = off)"))?;
                cache_ram_bytes = Some((gib * (1u64 << 30) as f64) as u64);
            }
            "--response-store" => {
                let s = options.value()?;
                response_store.entries = s
                    .parse()
                    .map_err(|_| format!("invalid --response-store '{s}' (responses, 0 = off)"))?;
            }
            "--response-store-mb" => {
                let s = options.value()?;
                response_store.bytes = s
                    .parse::<u64>()
                    .ok()
                    .and_then(|mb| mb.checked_mul(1 << 20))
                    .ok_or_else(|| format!("invalid --response-store-mb '{s}' (MiB)"))?;
            }
            "--queue-config" => {
                queue_config = Some(options.path()?)
            }
            "--api-key" => api_key = Some(options.value()?),
            "--a2ui" => a2ui = true,
            "--ghost-drafts" => ghost_drafts = true,
            "--a2ui-prompt" => {
                a2ui_prompt = Some(options.path()?)
            }
            "--tls-cert" => tls_cert = Some(options.path()?),
            "--tls-key" => tls_key = Some(options.path()?),
            "--tls-http" => {
                use gaudium::core::listener::PlainHttpMode as M;
                let s = options.value()?;
                tls_http = match s.as_str() {
                    "redirect" => M::LsHttpRedirect,
                    "allow" => M::LsHttpAllow,
                    "strict" => M::LsHttpStrict,
                    _ => {
                        return Err(format!(
                            "invalid --tls-http '{s}' (expected redirect, allow or strict)"
                        ))
                    }
                };
            }
            "--hsts-max-age" => {
                let s = options.value()?;
                hsts_max_age = Some(
                    s.parse()
                        .ok()
                        .filter(|&n: &u64| n <= 63_072_000)
                        .ok_or_else(|| {
                            format!("invalid --hsts-max-age '{s}' (seconds, 0 to 63072000)")
                        })?,
                );
            }
            "--http-max-header-kb" => {
                let s = options.value()?;
                http_head.bytes = s
                    .parse::<usize>()
                    .ok()
                    .filter(|n| (1..=1024).contains(n))
                    .ok_or_else(|| format!("invalid --http-max-header-kb '{s}' (1 to 1024 KiB)"))?
                    * 1024;
            }
            "--http-max-headers" => {
                let s = options.value()?;
                http_head.lines = s
                    .parse()
                    .ok()
                    .filter(|n| (1..=10_000).contains(n))
                    .ok_or_else(|| format!("invalid --http-max-headers '{s}' (1 to 10000)"))?;
            }
            "--mcp-proxy" => mcp_proxy.enabled = true,
            "--mcp-proxy-allow" => {
                options.repeatable();
                mcp_proxy.allow.push(options.value()?);
            }
            "--mcp-proxy-allow-private" => {
                options.repeatable();
                mcp_proxy.allow_private.push(options.value()?);
            }
            "--server-name" => {
                options.repeatable();
                mcp_proxy.server_names.push(options.value()?);
            }
            "--mcp-proxy-max-mb" => {
                let s = options.value()?;
                mcp_proxy.max_response_mb = s
                    .parse()
                    .map_err(|_| format!("invalid --mcp-proxy-max-mb '{s}'"))?;
            }
            "--mcp-proxy-timeout" => {
                let s = options.value()?;
                mcp_proxy.idle_timeout_s = s
                    .parse()
                    .map_err(|_| format!("invalid --mcp-proxy-timeout '{s}'"))?;
            }
            "--mcp-proxy-ca" => {
                mcp_proxy.ca_file = Some(options.path()?)
            }
            "--pdf-max-mb" => {
                let s = options.value()?;
                pdf.max_bytes = s
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| (1..=4096).contains(&n))
                    .ok_or_else(|| format!("invalid --pdf-max-mb '{s}' (MiB, 1 to 4096)"))?
                    << 20;
            }
            "--pdf-max-pages" => {
                let s = options.value()?;
                pdf.max_pages = s
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| (1..=1_000_000).contains(&n))
                    .ok_or_else(|| format!("invalid --pdf-max-pages '{s}' (1 to 1000000)"))?;
            }
            "--pdf-max-inflate-mb" => {
                let s = options.value()?;
                pdf.max_decoded = s
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| (1..=65_536).contains(&n))
                    .ok_or_else(|| {
                        format!("invalid --pdf-max-inflate-mb '{s}' (MiB, 1 to 65536)")
                    })?
                    << 20;
            }
            "--pdf-max-heap-mb" => {
                let s = options.value()?;
                pdf.max_heap = s
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| (1..=1_048_576).contains(&n))
                    .ok_or_else(|| {
                        format!("invalid --pdf-max-heap-mb '{s}' (MiB, 1 to 1048576)")
                    })?
                    << 20;
            }
            "--pdf-max-docs" => {
                let s = options.value()?;
                pdf.max_docs = s
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| (1..=100_000).contains(&n))
                    .ok_or_else(|| format!("invalid --pdf-max-docs '{s}' (1 to 100000)"))?;
            }
            "--pdf-max-forms" => {
                let s = options.value()?;
                pdf.max_forms = s
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| (1..=100_000_000).contains(&n))
                    .ok_or_else(|| format!("invalid --pdf-max-forms '{s}' (1 to 100000000)"))?;
            }
            "--pdf-max-work" => {
                let s = options.value()?;
                pdf.max_work = s
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| (1..=10_000_000_000).contains(&n))
                    .ok_or_else(|| format!("invalid --pdf-max-work '{s}' (1 to 10000000000)"))?;
            }
            "--verbose" => verbose = true,
            "--debug-endpoints" => debug_endpoints = true,
            "--xray" => xray = true,
            "--files-dir" => files_dir = Some(options.path()?),
            "--files-quota-gb" => {
                files_quota_gb = Some(parse_amount(
                    &options.value()?,
                    "--files-quota-gb",
                )?)
            }
            "--files-max-mb" => {
                files_max_mb = Some(parse_amount(
                    &options.value()?,
                    "--files-max-mb",
                )?)
            }
            "--files-max-count" => {
                let s = options.value()?;
                files_max_count = Some(
                    s.parse()
                        .ok()
                        .filter(|&n| n > 0)
                        .ok_or_else(|| format!("invalid --files-max-count '{s}' (at least 1)"))?,
                );
            }
            "--files-max-uploads" => {
                let s = options.value()?;
                files_max_uploads = Some(
                    s.parse()
                        .ok()
                        .filter(|n| (1..=4096).contains(n))
                        .ok_or_else(|| format!("invalid --files-max-uploads '{s}' (1 to 4096)"))?,
                );
            }
            "--files-min-rate-kb" => {
                let s = options.value()?;
                files_min_rate_kb = Some(
                    s.parse()
                        .ok()
                        .filter(|&n| n <= 1 << 20)
                        .ok_or_else(|| {
                            format!("invalid --files-min-rate-kb '{s}' (0 to 1048576 KiB/s)")
                        })?,
                );
            }
            "--batch-dir" => batch_dir = Some(options.path()?),
            "--batch-quota-gb" => {
                batch_quota_gb = Some(parse_amount(&options.value()?, "--batch-quota-gb")?)
            }
            "--batch-max-mb" => {
                batch_max_mb = Some(parse_amount(&options.value()?, "--batch-max-mb")?)
            }
            "--batch-max-requests" => {
                let s = options.value()?;
                batch_max_requests = Some(
                    s.parse()
                        .ok()
                        .filter(|n| (1..=1_000_000).contains(n))
                        .ok_or_else(|| format!("invalid --batch-max-requests '{s}' (1 to 1000000)"))?,
                );
            }
            "--batch-keep-days" => {
                let s = options.value()?;
                batch_keep_days = Some(
                    s.parse()
                        .ok()
                        .filter(|n| (1..=3650).contains(n))
                        .ok_or_else(|| format!("invalid --batch-keep-days '{s}' (1 to 3650)"))?,
                );
            }
            other => return Err(format!("unknown --serve flag '{other}'")),
        }
        options.finish_option()?;
    }
    turn.command()?;
    if let Some(msg) = retired {
        return Err(msg.into());
    }
    // Finish checking the selected generation mode before the front
    // options create directories or install process-wide settings.
    let dfusion = df_args.finish()?;
    if mock_speed.is_some() && !mock_engine {
        return Err("--mock-speed needs --mock-engine".into());
    }
    if dfusion.is_some() && mock_engine {
        return Err("DFusion needs a live generation engine".into());
    }
    let live = !mock_engine || direct.configured();
    turn.front().check_mode("--serve", live);
    if models.is_empty() {
        if let Ok(m) = env::var("GAUDIUM_MODEL") {
            if !m.is_empty() {
                models.push(parse_model_arg(&m));
            }
        }
    }
    let diagnostic = !matches!(
        (direct_reader.as_deref(), direct_plan.as_deref()),
        (None, None) | (Some("reports"), Some("token"))
    );
    let q4_profile = direct_nic.is_some();
    let stock_profile = stock_nic.is_some() || q3_nic.is_some();
    // A managed registry may add text aliases to this start, so one Qwen3 or Qwen4 model takes the
    // routed server too, and a start without text models leaves their owners to the restore.
    let managed_registry = gaudium::server::registry_managed();
    let standalone_q3 = dfusion.is_none() && !managed_registry;
    let diagnostic_q4 = diagnostic && !managed_registry;
    direct.check_serve_front(
        turn.front(),
        models.len(),
        standalone_q3,
        diagnostic_q4,
        q4_profile,
        stock_profile,
    )?;
    // A managed server validates names once its saved aliases have been restored.
    let task = turn.explicit_task();
    if task && !managed_registry {
        if models.is_empty() {
            return Err("missing --model <checkpoint> (or GAUDIUM_MODEL env var)".into());
        }
        for id in per_model.iter().map(|(id, _)| id).chain(direct.ids.iter().flatten()) {
            gaudium::server::require_model_alias(&models, id)?;
        }
    }
    // With no kernel directory the image-only listener uses the host flow reference.
    let image_service = cfg!(all(target_os = "linux", target_arch = "x86_64"))
        && models.iter().any(|m| m.dir.join("model_index.json").is_file());
    let image_only = image_service && models.iter().all(|m| m.dir.join("model_index.json").is_file());
    let kernels_dir = match kernels_dir {
        Some(d) => d,
        None if mock_engine || image_only => PathBuf::new(),
        None => return Err("missing --kernels <dir> (or GAUDIUM_KERNELS)".into()),
    };
    if ui_dir.is_none() {
        let default_ui = PathBuf::from("ui");
        if default_ui.is_dir() {
            ui_dir = Some(default_ui);
        }
    }

    let hsts_max_age =
        gaudium::server::hsts_max_age_for(tls_cert.is_some(), port, hsts_max_age)?;

    let mock_engine = mock_engine
        .then(|| mock_speed.unwrap_or(gaudium::engine::mock::DEFAULT_TOK_S));

    if files_dir.is_none()
        && (files_quota_gb.is_some()
            || files_max_mb.is_some()
            || files_max_count.is_some()
            || files_max_uploads.is_some()
            || files_min_rate_kb.is_some())
    {
        return Err("--files-quota-gb, --files-max-mb, --files-max-count, --files-max-uploads and \
                    --files-min-rate-kb need --files-dir"
            .into());
    }
    if batch_dir.is_none()
        && (batch_quota_gb.is_some() || batch_max_mb.is_some() || batch_max_requests.is_some() || batch_keep_days.is_some())
    {
        return Err("--batch-quota-gb, --batch-max-mb, --batch-max-requests and --batch-keep-days need --batch-dir".into());
    }
    let batches = {
        use gaudium::server::batches as b;
        b::BatchOptions {
            dir: batch_dir,
            quota_bytes: batch_quota_gb.map_or(b::DEFAULT_QUOTA_BYTES, |g| (g * (1u64 << 30) as f64) as u64),
            max_requests: batch_max_requests.unwrap_or(b::DEFAULT_MAX_REQUESTS),
            max_input_bytes: batch_max_mb.map_or(b::DEFAULT_MAX_INPUT_BYTES, |m| (m * (1u64 << 20) as f64) as u64),
            keep_secs: batch_keep_days.unwrap_or(b::DEFAULT_KEEP_DAYS) * 86_400,
        }
    };
    let files = gaudium::server::file_store::FileStoreOptions {
        dir: files_dir,
        quota_bytes: files_quota_gb.map_or(
            gaudium::server::file_store::DEFAULT_QUOTA_BYTES,
            |g| (g * (1u64 << 30) as f64) as u64,
        ),
        max_file_bytes: files_max_mb.map_or(
            gaudium::server::file_store::DEFAULT_MAX_FILE_BYTES,
            |m| (m * (1u64 << 20) as f64) as u64,
        ),
        max_files: files_max_count.unwrap_or(gaudium::server::file_store::DEFAULT_MAX_FILES),
        max_uploads: files_max_uploads
            .unwrap_or(gaudium::server::file_store::DEFAULT_MAX_UPLOADS),
        min_rate_bytes: files_min_rate_kb
            .map_or(gaudium::server::file_store::DEFAULT_MIN_RATE_BYTES, |k| k << 10),
    };

    if turn.front().own_card() {
        if card_queue_tool.is_some() {
            return Err(format!("{} is for a machine without a card queue, so it does not go together with --card-queue", gaudium::own_card::FLAG));
        }
        gaudium::own_card::one_card(server_cards.is_some() || per_model.iter().any(|(_, o)| o.cards.is_some()))?;
    }
    if card_queue_tool.is_some() && idle_park_given {
        return Err("--idle-park and --card-queue do not go together: with --card-queue the card is given back by --idle-yield and --idle-release".into());
    }
    if card_queue_tool.is_some()
        && card_lane != gaudium::server::CardLane::Normal
        && card_lease > gaudium::server::CardQueueConfig::SHORT_LANE_LEASE_MIN
    {
        return Err(format!(
            "--card-lease {card_lease}: the {} lane takes at most {} minutes per renewal (renewals run every 30 s); use --card-lane normal for a longer lease",
            card_lane.name(),
            gaudium::server::CardQueueConfig::SHORT_LANE_LEASE_MIN
        ));
    }
    let card_queue_dir = match (&card_queue_tool, card_queue_dir) {
        (Some(tool), None) => Some(gaudium::server::CardQueueConfig::default_dir(tool)?),
        (_, dir) => dir,
    };
    let telemetry = match (card_telemetry, card_telemetry_device) {
        (Some(v), dev) => Some(gaudium::server::telemetry::SourceSpec::parse(&v, dev.unwrap_or(0))?),
        (None, Some(_)) => return Err("--card-telemetry-device needs --card-telemetry".into()),
        (None, None) => None,
    };

    // The checkpoints name every Direct owner that no option does.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let prompt_commit = gaudium::engine::qwen4::direct::prefill_commit_asked()?;
    let registry_may_add_text =
        managed_registry && (models.is_empty() || image_only) && mock_engine.is_none();
    if live {
        direct.serve(&models, standalone_q3, diagnostic_q4)?;
        // Apply the standalone front-option guard to routes that open a standalone Direct server
        // (`ids` empty), and the shared routed guard to every routed server (one model or several).
        // TODO(proof #1217): every standalone Direct server route checks standalone front
        // controls before global setup, and every routed server route (one model or several) checks
        // routed front controls consistently.
        for ((target, file), ids) in gaudium::engine::direct_target::FAMILIES
            .into_iter()
            .zip(&direct.h6)
            .zip(&direct.ids)
        {
            if file.is_some() {
                if ids.is_empty() {
                    super::direct::check_controls(target.engine, turn.front(), q4_profile, stock_profile);
                } else {
                    super::direct::check_routed_controls(target.engine, turn.front(), models.len(), q4_profile, stock_profile);
                }
            }
        }
    }
    // (a text model that only the registry names takes these)
    let defaults = gaudium::server::DirectDefaults {
        h6: direct.default_h6(),
        stock_nic: stock_nic.clone(),
        q4_nic: direct_nic.clone().map(PathBuf::from),
        cards: server_cards.clone(),
        nemochonk_transport: Some(server_nc_transport),
    };
    let [q3_h6, direct_h6, mg_h6, g4_h6, ik2_h6, nc_h6] = direct.h6.clone();
    let [.., nc_models] = &direct.ids;
    // A routed server checks each selected Qwen4 alias itself.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if prompt_commit && direct_h6.is_none() {
        return Err("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT=1 requires a Qwen4 Direct model".into());
    }
    // TODO(proof #1217): a managed registry start never bypasses restoration into the
    // standalone diagnostic Qwen4 path or silently drops pending registry additions.
    if managed_registry && diagnostic {
        // A routed alias says first which value, lane count or schedule it refuses.
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        for id in &direct.ids[1] {
            let lanes = per_model.iter().find(|(k, _)| k == id).and_then(|(_, o)| o.parallel).unwrap_or(parallel);
            gaudium::engine::qwen4::direct::Options::routed(direct_reader.as_deref(), direct_plan.as_deref(), lanes)
                .map_err(|e| format!("Direct alias {id}: {e} (diagnostic --q4-direct-plan and --q4-direct-g2r1 modes do not support GAUDIUM_MODEL_REGISTRY)"))?;
        }
        return Err(
            "diagnostic --q4-direct-plan and --q4-direct-g2r1 modes do not support GAUDIUM_MODEL_REGISTRY; unset GAUDIUM_MODEL_REGISTRY or use --q4-direct-g2r1 reports --q4-direct-plan token"
                .into(),
        );
    }
    // A restored Qwen4 owner needs the common H6, even when another family
    // already has an explicit deployment on the command line.
    let q4_options = q4_profile || direct_plan.is_some() || direct_reader.is_some();
    if direct_h6.is_none() && q4_options {
        if !managed_registry || mock_engine.is_some() || defaults.h6.is_none() {
            return Err("Direct-SCAL server options require a Qwen4 Direct model".into());
        }
        super::direct::check_restored_controls(
            gaudium::engine::option_support::DirectEngine::Qwen4, turn.front(), models.is_empty(), q4_profile, stock_profile,
        );
    }
    // When a managed registry can still bind a stock-firmware Direct family (via common H6 or
    // registry-only/image-only startup), defer `--direct-nic` until restored aliases bind.
    let stock_selected = q3_h6.is_some()
        || mg_h6.is_some()
        || g4_h6.is_some()
        || ik2_h6.is_some()
        || nc_h6.is_some();
    let defer_stock_nic = !stock_selected
        && managed_registry
        && mock_engine.is_none()
        && (registry_may_add_text || defaults.h6.is_some());
    let (q3_nic, [mg_nic, g4_nic, ik2_nic, nc_nic]) = if defer_stock_nic {
        if stock_nic.is_some() && q3_nic.is_some() {
            return Err("give the Direct NIC profile once: --direct-nic or --q3-direct-nic".into());
        }
        if q3_nic.is_some() {
            return Err("--q3-direct-nic requires --q3-direct".into());
        }
        (None, [None, None, None, None])
    } else {
        gaudium::observatory::stock_profiles(
            stock_nic, q3_nic, q3_h6.is_some(), [mg_h6.is_some(), g4_h6.is_some(), ik2_h6.is_some(), nc_h6.is_some()],
        )?
    };

    let direct_front = turn.front().standalone();
    if image_service {
        if turn.front().taps() || turn.front().captures() || turn.front().steers() || turn.front().has_store() {
            return Err("image aliases do not support decoder taps or a prompt store".into());
        }
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            if !direct_front || dfusion.is_some() {
                return Err("image serving requires stock Direct-SCAL without global runtime overrides".into());
            }
            if mock_engine.is_some() {
                return Err("image serving requires a real Direct owner without mock mode".into());
            }
        }
    } else if !registry_may_add_text && turn.front().observatory() {
        let targets = [
            (direct_h6.is_some(), direct_h6.is_some() && q4_profile),
            (q3_h6.is_some(), q3_nic.is_some()),
            (mg_h6.is_some(), mg_nic.is_some()),
            (g4_h6.is_some(), g4_nic.is_some()),
            (ik2_h6.is_some(), ik2_nic.is_some()),
            (nc_h6.is_some(), nc_nic.is_some()),
        ];
        if !targets.iter().any(|t| t.0) || targets.iter().any(|&(model, profile)| model != profile) {
            return Err("Observatory requires Direct and its staged observer profile for every Direct model (--direct-nic or --q4-direct-nic).".into());
        }
    }
    if direct.ids.iter().all(Vec::is_empty) {
        if q3_h6.is_some()
            && (direct_h6.is_some() || !direct_front || !args.first().is_some_and(|a| a == "--serve"))
        {
            return Err("--q3-direct requires --serve first, with only optional NIC taps and no other backend".into());
        }
        if direct_h6.is_some() {
            if !args.first().is_some_and(|s| s == "--serve") {
                return Err("--q4-direct requires --serve first after any tap flags".into());
            }
            if !direct_front {
                return Err("--q4-direct requires --serve without global runtime options except Direct NIC taps".into());
            }
        }
    }
    let card_queue = card_queue_tool.map(|tool| gaudium::server::CardQueueConfig {
        dir: card_queue_dir.clone().unwrap_or_default(),
        owner: card_owner
            .clone()
            .or_else(|| env::var("GAUDI_CARD_OWNER").ok().filter(|o| !o.is_empty()))
            .unwrap_or_else(|| "server/gaudium".into()),
        lease_min: card_lease,
        lane: card_lane,
        limits: gaudium::core::card_share::IdleLimits {
            yield_s: idle_yield,
            pause_s: card_fair_pause,
            fair_s: card_fair_wait,
            release_s: idle_release,
            max_wait_s: card_fair_max_wait,
        },
        control: gaudium::server::CardControl::from_env(),
        beat_s: 30,
        release_wait_s: 60,
        recheck_s: 15,
        tool,
    });
    // TODO(proof #1217): both `serve` and `--serve` run `turn.begin()` only after
    // option, queue, H6, kernels, route, observatory and NIC profile validation succeed.
    if direct.ids.iter().any(|ids| !ids.is_empty()) {
        gaudium::server::check_routed_options(
            direct.ids.each_ref().map(Vec::as_slice), &per_model, server_cards.as_deref(), card_queue.as_ref(), &profile,
        )?;
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        gaudium::server::check_q4_choice(&direct.ids[1], &per_model, parallel, direct_reader.as_deref(), direct_plan.as_deref())?;
    }
    direct.check_files(&kernels_dir, mock_engine.is_some())?;
    turn.begin_as(live)?;
    if let Some(limit) = stop_limit {
        gaudium::engine::direct_left::set_stop_limit(limit);
    }
    let mut cfg = ServerConfig {
        dfusion,
        host,
        port,
        models,
        kernels_dir,
        ui_dir,
        max_ctx,
        cache_dir,
        no_cache,
        lazy,
        mock_engine,
        idle_park_secs: if card_queue.is_some() { 0 } else { idle_park_secs },
        queue_config,
        card_queue,
        api_key,
        a2ui,
        a2ui_prompt,
        ghost_drafts,
        verbose,
        debug_endpoints,
        xray,
        per_model,
        draft_k,
        draft_tokens,
        draft_step,
        vision,
        vision_max_patches,
        vision_max_tokens,
        vision_host,
        vision_host_mb,
        audio_max_tokens,
        prefix_slots,
        prefix_cache_asked,
        mcp_proxy,
        pdf,
        tls_cert,
        tls_key,
        tls_http,
        hsts_max_age,
        http_head,
        ple_tier,
        cache_ram_bytes,
        parallel,
        max_choices,
        profile,
        response_store,
        files,
        batches,
        turn_prefill,
        vdec,
        loop_guard,
        embed_batch,
        pooling,
        embeddings,
        switch_hold_secs,
        exit_on_card_fault,
    };
    // The image pipeline samples host residuals. It sends no observer commands.
    if image_service {
        if gaudium::nic::options::get().any() || gaudium::prompt_store::config().is_some() {
            return Err("image aliases do not support decoder taps or a prompt store".into());
        }
    } else if !registry_may_add_text {
        gaudium::observatory::validate_targets(&[
            (direct_h6.is_some(), direct_h6.is_some() && q4_profile),
            (q3_h6.is_some(), q3_nic.is_some()),
            (mg_h6.is_some(), mg_nic.is_some()),
            (g4_h6.is_some(), g4_nic.is_some()),
            (ik2_h6.is_some(), ik2_nic.is_some()),
            (nc_h6.is_some(), nc_nic.is_some()),
        ])?;
    }
    if let Some(telemetry) = telemetry {
        gaudium::server::telemetry::configure(telemetry);
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if image_service {
        if !direct_front || cfg.dfusion.is_some() {
            return Err("image serving requires stock Direct-SCAL without global runtime overrides".into());
        }
        if mock_engine.is_some() {
            return Err("image serving requires a real Direct owner without mock mode".into());
        }
        if image_only && !managed_registry {
            return gaudium::server::images::serve(cfg, &serve_flags);
        }
    }
    if !managed_registry {
        for (id, _) in &gaudium::nic::options::configured().probes_by_model {
            gaudium::server::require_model_alias(&cfg.models, id)?;
        }
    }
    // Live managed starts check the installed patches once the registry has bound every owner.
    if !managed_registry || cfg.mock_engine.is_some() {
        gaudium::weight_patch::options().validate_aliases(&cfg, direct.ids.each_ref().map(Vec::as_slice))?;
    }
    for id in direct.ids.iter().flatten() {
        let idx = match cfg.per_model.iter().position(|(k, _)| k == id) {
            Some(j) => j,
            None => {
                cfg.per_model.push((id.clone(), ModelRunOptions::default()));
                cfg.per_model.len() - 1
            }
        };
        if cfg.per_model[idx].1.cards.is_none() {
            cfg.per_model[idx].1.cards = server_cards.clone();
        }
        if nc_models.contains(id) && cfg.per_model[idx].1.nemochonk_transport.is_none() {
            cfg.per_model[idx].1.nemochonk_transport = Some(server_nc_transport);
        }
    }
    if registry_may_add_text || direct.ids.iter().any(|ids| !ids.is_empty()) {
        // With Qwen4 options the routed entry point must keep the reader and
        // schedule even if the registry supplies every text alias.
        if registry_may_add_text && !q4_options {
            return gaudium::server::run_managed_server_with_defaults(
                cfg,
                defaults,
                image_only.then_some(serve_flags.as_slice()),
            );
        }
        if !serve_flags.contains(&"--serve") {
            return Err("Direct aliases require --serve".into());
        }
        let h6 = [q3_h6, direct_h6, mg_h6, g4_h6, ik2_h6, nc_h6];
        let profiles = [q3_nic, defaults.q4_nic.clone(), mg_nic, g4_nic, ik2_nic, nc_nic];
        let owners = std::array::from_fn(|i| h6[i].as_ref().map(|file| gaudium::server::DirectAliases {
            ids: &direct.ids[i],
            h6: file.clone(),
            profile: profiles[i].clone(),
        }));
        return gaudium::server::run_routed_server_with_defaults(
            cfg,
            owners,
            defaults,
            direct_reader.as_deref(),
            direct_plan.as_deref(),
        );
    }
    if let Some(h6) = q3_h6 {
        if direct_h6.is_some() || !direct_front || !args.first().is_some_and(|a| a == "--serve") {
            return Err("--q3-direct requires --serve first, with only optional NIC taps and no other backend".into());
        }
        return gaudium::server::run_dspine_server(cfg, &serve_flags, h6, q3_nic);
    }
    if let Some(h6) = direct_h6 {
        if !args.first().is_some_and(|s| s == "--serve") {
            return Err("--q4-direct requires --serve first after any tap flags".into());
        }
        if !direct_front {
            return Err("--q4-direct requires --serve without global runtime options except Direct NIC taps".into());
        }
        return gaudium::server::run_direct_server(
            cfg, &serve_flags, h6, direct_nic.map(PathBuf::from),
            direct_reader.as_deref(), direct_plan.as_deref(),
        );
    }
    run_server(cfg)
}


//! `--serve` CLI argument parser and server configuration builder.

use std::env;
use std::path::{Path, PathBuf};

use gaudium::engine::fp8_graph::WeightPrecision;
use gaudium::engine::qwen3::KV_CHUNK;
use gaudium::server::{
    parse_model_arg, run_server, ModelRunOptions, ProxyOptions, ServerConfig,
};
use gaudium::synapse::recipe_cache::RecipeCache;
use gaudium::synapse::recipe_trim;

use super::options::{parse_amount, parse_switch, MAX_PREFIX_SLOTS};

pub(super) fn run_serve(args: &[String], turn: &mut super::turn::Turn) -> Result<(), String> {
    let mut step_prefill = false;
    let mut direct_h6 = None;
    let mut direct_nic = None;
    let mut q3_h6: Option<PathBuf> = None;
    let mut q3_nic: Option<PathBuf> = None;
    // One staged profile for every Direct backend on the stock compute firmware.
    let mut stock_nic: Option<PathBuf> = None;
    let mut direct_reader = None;
    let mut direct_plan = None;
    let mut mg_h6: Option<PathBuf> = None;
    let mut g4_h6: Option<PathBuf> = None;
    let mut ik2_h6: Option<PathBuf> = None;
    let mut nc_h6: Option<PathBuf> = None;
    let mut q3_models = Vec::new();
    let mut direct_models = Vec::new();
    let mut mg_models = Vec::new();
    let mut g4_models = Vec::new();
    let mut ik2_models = Vec::new();
    let mut nc_models = Vec::new();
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
    let mut build_cache = false;
    let mut recipe_preparation = gaudium::server::RecipePreparation::default();
    let mut build_cache_only: Vec<String> = Vec::new();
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
    let mut cache_max_gb: Option<f64> = None;
    let mut cache_keep_days: Option<f64> = None;
    let mut cache_trim_every: Option<u64> = None;
    let mut profile: Vec<gaudium::synapse::profiler::ProfileWindow> = Vec::new();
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

    let mut i = 0usize;
    while i < args.len() {
        let flag = args[i].as_str();
        let next_val = |idx: &mut usize, name: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing value for {name}"))
        };
        if turn.reads(args, i) {
            return Ok(());
        }
        if flag.starts_with("--dfusion-") {
            df_args.set(flag, next_val(&mut i, flag)?)?;
            i += 1;
            continue;
        }
        serve_flags.push(flag);
        match flag {
            "--help" | "-h" => {}
            "--serve" => {}
            "--q3-direct" | "--q3-direct-nic" | "--direct-nic" => {
                let slot = match flag {
                    "--q3-direct" => &mut q3_h6,
                    "--q3-direct-nic" => &mut q3_nic,
                    _ => &mut stock_nic,
                };
                let path = PathBuf::from(next_val(&mut i, flag)?);
                if path.as_os_str().is_empty() || (flag != "--q3-direct" && !path.is_absolute()) || slot.replace(path).is_some() {
                    return Err(format!("{flag} requires one path and the NIC directory must be absolute"));
                }
            }
            "--q4-step-prefill" => {
                if std::mem::replace(&mut step_prefill, true) {
                    return Err("duplicate --q4-step-prefill".into());
                }
            }
            "--q3-direct-model" => q3_models.push(next_val(&mut i, flag)?),
            "--q4-direct-model" => direct_models.push(next_val(&mut i, flag)?),
            "--mg-direct-model" => mg_models.push(next_val(&mut i, flag)?),
            "--mg-direct" => {
                let path = PathBuf::from(next_val(&mut i, flag)?);
                if path.as_os_str().is_empty() || mg_h6.replace(path).is_some() {
                    return Err("--mg-direct requires one H6 path".into());
                }
            }
            "--g4-direct-model" => g4_models.push(next_val(&mut i, flag)?),
            "--g4-direct" => {
                let path = PathBuf::from(next_val(&mut i, flag)?);
                if path.as_os_str().is_empty() || g4_h6.replace(path).is_some() {
                    return Err("--g4-direct requires one H6 path".into());
                }
            }
            "--ik2-direct-model" => ik2_models.push(next_val(&mut i, flag)?),
            "--ik2-direct" => {
                let path = PathBuf::from(next_val(&mut i, flag)?);
                if path.as_os_str().is_empty() || ik2_h6.replace(path).is_some() {
                    return Err("--ik2-direct requires one H6 path".into());
                }
            }
            "--nemochonk-direct-model" => nc_models.push(next_val(&mut i, flag)?),
            "--nemochonk-direct" => {
                let path = PathBuf::from(next_val(&mut i, flag)?);
                if path.as_os_str().is_empty() || nc_h6.replace(path).is_some() {
                    return Err("--nemochonk-direct requires one H6 path".into());
                }
            }
            "--cards" => {
                let raw = next_val(&mut i, flag)?;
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
                    &next_val(&mut i, flag)?,
                )?;
            }
            "--nemochonk-net-fw" => server_nc_transport.allow_network_firmware = true,
            "--nemochonk-verify-transport" => server_nc_transport.verify_integrity = true,
            "--q4-direct" | "--q4-direct-nic" | "--q4-direct-plan" | "--q4-direct-g2r1" => {
                let slot = match flag {
                    "--q4-direct" => &mut direct_h6,
                    "--q4-direct-nic" => &mut direct_nic,
                    "--q4-direct-plan" => &mut direct_plan,
                    _ => &mut direct_reader,
                };
                if slot.replace(next_val(&mut i, flag)?).is_some() {
                    return Err(format!("duplicate {flag}"));
                }
            }
            "--draft-model" => {
                let raw = next_val(&mut i, "--draft-model")?;
                let (opts, path) = model_opt(&mut per_model, &raw, "--draft-model")?;
                if path.as_os_str() == "mtp" {
                    opts.own_mtp = true;
                } else {
                    opts.draft_model = Some(path);
                }
            }
            "--draft-beside" => {
                let raw = next_val(&mut i, "--draft-beside")?;
                let (opts, path) = model_opt(&mut per_model, &raw, "--draft-beside")?;
                opts.draft_beside = Some(path);
            }
            "--moe-form" => {
                let raw = next_val(&mut i, "--moe-form")?;
                let (opts, form) = model_opt(&mut per_model, &raw, "--moe-form")?;
                opts.moe_form = Some(match form.to_str() {
                    Some("auto") => gaudium::verified::IkMoeForm::IkMoeAuto,
                    Some("routed") => gaudium::verified::IkMoeForm::IkMoeRouted,
                    Some("dense") => gaudium::verified::IkMoeForm::IkMoeDense,
                    _ => {
                        return Err(format!(
                            "--moe-form expects <model id>=auto|dense|routed, got '{raw}'"
                        ))
                    }
                });
            }
            "--draft-fp8" => {
                let raw = next_val(&mut i, "--draft-fp8")?;
                let (opts, v) = model_opt(&mut per_model, &raw, "--draft-fp8")?;
                opts.draft_fp8 = Some(parse_switch(&v.to_string_lossy(), "--draft-fp8 <model id>=")?);
            }
            "--moe-lanes" => {
                let raw = next_val(&mut i, "--moe-lanes")?;
                let (opts, v) = model_opt(&mut per_model, &raw, "--moe-lanes")?;
                opts.moe_lanes = match v.to_str() {
                    Some("on") => true,
                    Some("off") => false,
                    _ => return Err(format!("--moe-lanes expects <model id>=on|off, got '{raw}'")),
                };
            }
            "--moe-cache-mb" | "--moe-cache-host-mb" => {
                let flag = args[i].clone();
                let raw = next_val(&mut i, &flag)?;
                let (opts, mb) = model_opt(&mut per_model, &raw, &flag)?;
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
                let raw = next_val(&mut i, "--moe-cache-tier")?;
                let (opts, t) = model_opt(&mut per_model, &raw, "--moe-cache-tier")?;
                opts.moe_cache_tier = t.to_str().unwrap_or_default().parse()?;
            }
            "--precision" => {
                let raw = next_val(&mut i, "--precision")?;
                let (opts, p) = model_opt(&mut per_model, &raw, "--precision")?;
                opts.precision =
                    Some(p.to_str().and_then(WeightPrecision::parse).ok_or_else(|| {
                        format!(
                            "--precision expects <model id>=auto|bf16|fp8|fp8-all|hybrid-moe-fp8|lbf16, got '{raw}'"
                        )
                    })?);
            }
            "--lm-head" => {
                let raw = next_val(&mut i, "--lm-head")?;
                let (opts, p) = model_opt(&mut per_model, &raw, "--lm-head")?;
                opts.lm_head = Some(
                    p.to_str()
                        .and_then(gaudium::engine::lm_head::LmHeadPrecision::parse)
                        .ok_or_else(|| {
                            format!("--lm-head expects <model id>=bf16|fp8|fp8-amax, got '{raw}'")
                        })?,
                );
            }
            "--model-ctx" => {
                let raw = next_val(&mut i, "--model-ctx")?;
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
                let raw = next_val(&mut i, "--embed-batch")?;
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
                let raw = next_val(&mut i, "--pooling")?;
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
                let raw = next_val(&mut i, "--effort-levels")?;
                let (opts, list) = model_opt(&mut per_model, &raw, "--effort-levels")?;
                opts.effort_levels = Some(
                    gaudium::core::effort::EffortLevels::parse(list.to_str().unwrap_or(""))
                        .map_err(|e| format!("--effort-levels: {e}"))?,
                );
            }
            "--no-vision" => vision = false,
            "--vision-max-patches" => {
                let s = next_val(&mut i, "--vision-max-patches")?;
                vision_max_patches = s
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| format!("invalid --vision-max-patches '{s}'"))?;
            }
            "--vision-max-tokens" => {
                let s = next_val(&mut i, "--vision-max-tokens")?;
                vision_max_tokens = s
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| format!("invalid --vision-max-tokens '{s}'"))?;
            }
            "--audio-max-tokens" => {
                let s = next_val(&mut i, "--audio-max-tokens")?;
                audio_max_tokens = s
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| n <= gaudium::engine::gemma4::audio::MAX_REQUEST_TOKENS)
                    .ok_or_else(|| format!("invalid --audio-max-tokens '{s}' (0 to 16777216)"))?;
            }
            "--vision-host" => vision_host = true,
            "--vision-host-mb" => {
                let s = next_val(&mut i, "--vision-host-mb")?;
                vision_host_mb = s
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --vision-host-mb '{s}'"))?;
            }
            "--ple-tier" => ple_tier = Some(next_val(&mut i, "--ple-tier")?.parse()?),
            "--model-ple-tier" => {
                let raw = next_val(&mut i, "--model-ple-tier")?;
                let (opts, spec) = model_opt(&mut per_model, &raw, "--model-ple-tier")?;
                opts.ple_tier = Some(spec.to_str().ok_or("invalid PLE storage spec")?.parse()?);
            }
            "--model-vision" => {
                let raw = next_val(&mut i, "--model-vision")?;
                let (opts, v) = model_opt(&mut per_model, &raw, "--model-vision")?;
                match v.to_str() {
                    Some("off") => {
                        opts.vision_patches = Some(0);
                        opts.vision_device = None;
                    }
                    Some("host") => {
                        opts.vision_device = Some(gaudium::verified::VisDevice::VisHost);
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
                        opts.vision_device = Some(gaudium::verified::VisDevice::VisHost);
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
                        opts.vision_device = Some(gaudium::verified::VisDevice::VisCard);
                        opts.vision_patches = Some(n);
                    }
                }
            }
            "--vdec" => {
                let s = next_val(&mut i, "--vdec")?;
                vdec.mode = gaudium::media::parse_vdec_mode(&s)?;
            }
            "--vdec-cpu-hevc" => vdec.cpu_hevc = true,
            "--vdec-pool" => {
                let s = next_val(&mut i, "--vdec-pool")?;
                vdec.pool_bytes = gaudium::media::parse_vdec_pool_size(&s)?;
            }
            "--vdec-split" => {
                let s = next_val(&mut i, "--vdec-split")?;
                vdec.hbm_bps = gaudium::media::parse_vdec_split(&s)?;
            }
            "--fp8-act" => {
                let raw = next_val(&mut i, "--fp8-act")?;
                let (opts, path) = model_opt(&mut per_model, &raw, "--fp8-act")?;
                opts.fp8_act = Some(path);
            }
            "--fp8-cache" => {
                let raw = next_val(&mut i, "--fp8-cache")?;
                let (opts, path) = model_opt(&mut per_model, &raw, "--fp8-cache")?;
                opts.fp8_cache = Some(path);
            }
            "--kv-cache" => {
                let raw = next_val(&mut i, "--kv-cache")?;
                let (opts, d) = model_opt(&mut per_model, &raw, "--kv-cache")?;
                let (kv_dtype, values) = d
                    .to_str()
                    .and_then(gaudium::core::kv_cache::parse_kv_cache)
                    .ok_or_else(|| format!("--kv-cache expects <model id>=bf16|bf16-fp8|fp8|k8v4, got '{raw}'"))?;
                (opts.kv_dtype, opts.kv_fp8_values) = (Some(kv_dtype), values);
            }
            "--indexer-cache" => {
                let raw = next_val(&mut i, "--indexer-cache")?;
                let (opts, d) = model_opt(&mut per_model, &raw, "--indexer-cache")?;
                let parsed = match d.to_str() {
                    Some("fp8") => gaudium::verified::KvDtype::KvFp8,
                    Some("bf16") => gaudium::verified::KvDtype::KvBf16,
                    _ => {
                        return Err(format!(
                            "--indexer-cache expects <model id>=fp8|bf16, got '{raw}'"
                        ))
                    }
                };
                opts.indexer_kv_dtype = Some(parsed);
            }
            "--kv-scales" => {
                let raw = next_val(&mut i, "--kv-scales")?;
                let (opts, path) = model_opt(&mut per_model, &raw, "--kv-scales")?;
                opts.kv_scales = Some(path);
            }
            "--rope-scaling" => {
                let raw = next_val(&mut i, "--rope-scaling")?;
                let (opts, s) = model_opt(&mut per_model, &raw, "--rope-scaling")?;
                opts.rope_scaling = gaudium::engine::rope::RopeScaling::parse(&s.to_string_lossy())?;
            }
            "--draft-k" => {
                draft_k = next_val(&mut i, "--draft-k")?
                    .split(',')
                    .map(|s| s.trim().parse::<u64>())
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| "invalid --draft-k".to_string())?;
            }
            // one model's own lookup rows
            "--draft-lookup" if args.get(i + 1).is_some_and(|v| v.contains('=')) => {
                let raw = next_val(&mut i, "--draft-lookup")?;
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
                let v = next_val(&mut i, f)?;
                draft_step.set_draft_option(f, &v)?;
            }
            "--host" => host = next_val(&mut i, "--host")?,
            "--port" => {
                let s = next_val(&mut i, "--port")?;
                port = s.parse().map_err(|_| format!("invalid --port '{s}'"))?;
            }
            "--model" => {
                let s = next_val(&mut i, "--model")?;
                models.push(parse_model_arg(&s));
            }
            "--kernels" => kernels_dir = Some(PathBuf::from(next_val(&mut i, "--kernels")?)),
            "--ui-dir" => ui_dir = Some(PathBuf::from(next_val(&mut i, "--ui-dir")?)),
            "--max-ctx" => {
                let s = next_val(&mut i, "--max-ctx")?;
                max_ctx = s.parse().map_err(|_| format!("invalid --max-ctx '{s}'"))?;
            }
            "--cache-dir" => cache_dir = Some(PathBuf::from(next_val(&mut i, "--cache-dir")?)),
            "--no-cache" => no_cache = true,
            "--cache-max-gb" => {
                cache_max_gb = Some(parse_amount(&next_val(&mut i, "--cache-max-gb")?, "--cache-max-gb")?)
            }
            "--cache-keep-days" => {
                cache_keep_days =
                    Some(parse_amount(&next_val(&mut i, "--cache-keep-days")?, "--cache-keep-days")?)
            }
            "--cache-trim-every" => {
                let s = next_val(&mut i, "--cache-trim-every")?;
                cache_trim_every = Some(
                    s.parse()
                        .ok()
                        .filter(|&m: &u64| m > 0)
                        .ok_or_else(|| format!("invalid --cache-trim-every '{s}' (minutes, > 0)"))?,
                );
            }
            "--profile-steps" => {
                profile.push(gaudium::synapse::profiler::ProfileWindow::parse(&next_val(
                    &mut i,
                    "--profile-steps",
                )?)?)
            }
            "--lazy" => lazy = true,
            "--turn-prefill" => turn_prefill = true,
            "--loop-guard" => {
                let s = next_val(&mut i, "--loop-guard")?;
                loop_guard = gaudium::server::loop_guard::Config::parse_flag(&s)?;
            }
            "--mock-engine" => mock_engine = true,
            "--mock-speed" => {
                let s = next_val(&mut i, "--mock-speed")?;
                mock_speed = Some(gaudium::engine::mock::parse_speed(&s)?);
            }
            "--build-cache" => build_cache = true,
            "--prepare-recipes" => recipe_preparation = next_val(&mut i, "--prepare-recipes")?.parse()?,
            "--build-cache-only" => {
                build_cache = true;
                build_cache_only.push(next_val(&mut i, "--build-cache-only")?);
            }
            "--idle-park" => {
                let s = next_val(&mut i, "--idle-park")?;
                idle_park_secs = s
                    .parse()
                    .map_err(|_| format!("invalid --idle-park '{s}'"))?;
                idle_park_given = true;
            }
            "--exit-on-card-fault" => exit_on_card_fault = Some(PathBuf::from(next_val(&mut i, "--exit-on-card-fault")?)),
            "--stop-limit" => {
                super::options::note_stop_limit(&mut stop_limit, &next_val(&mut i, "--stop-limit")?)?;
            }
            "--switch-hold" => {
                let raw = next_val(&mut i, "--switch-hold")?;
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
                card_queue_tool = Some(PathBuf::from(next_val(&mut i, "--card-queue")?))
            }
            "--card-queue-dir" => {
                card_queue_dir = Some(PathBuf::from(next_val(&mut i, "--card-queue-dir")?))
            }
            "--card-owner" => card_owner = Some(next_val(&mut i, "--card-owner")?),
            "--card-lane" => {
                card_lane = gaudium::server::CardLane::parse(&next_val(&mut i, "--card-lane")?)?
            }
            f @ ("--card-lease" | "--idle-yield" | "--idle-release" | "--card-fair-wait"
            | "--card-fair-pause" | "--card-fair-max-wait") => {
                let s = next_val(&mut i, f)?;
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
            "--card-telemetry" => card_telemetry = Some(next_val(&mut i, "--card-telemetry")?),
            "--card-telemetry-device" => {
                let s = next_val(&mut i, "--card-telemetry-device")?;
                card_telemetry_device = Some(
                    s.parse().map_err(|_| format!("invalid --card-telemetry-device '{s}'"))?,
                );
            }
            "--prefix-cache" => {
                let s = next_val(&mut i, "--prefix-cache")?;
                prefix_slots = s
                    .parse()
                    .ok()
                    .filter(|&n| gaudium::verified::ln_prefix_arg_ok(n, MAX_PREFIX_SLOTS))
                    .ok_or_else(|| {
                        format!("invalid --prefix-cache '{s}' (0..={MAX_PREFIX_SLOTS} positions)")
                    })?;
                prefix_cache_asked = true;
            }
            "--parallel" => {
                let s = next_val(&mut i, "--parallel")?;
                if s.contains('=') {
                    let (opts, n) = model_opt(&mut per_model, &s, "--parallel")?;
                    opts.parallel = Some(
                        n.to_str()
                            .and_then(|v| v.parse::<u64>().ok())
                            .filter(|&n| {
                                gaudium::verified::ln_lanes_arg_ok(n, gaudium::engine::MAX_EMBED_LANES)
                            })
                            .ok_or_else(|| {
                                format!(
                                    "--parallel expects <model id>=<1..={}>, got '{s}'",
                                    gaudium::engine::MAX_EMBED_LANES
                                )
                            })?,
                    );
                } else {
                    parallel = s
                        .parse()
                        .ok()
                        .filter(|&n| {
                            gaudium::verified::ln_lanes_arg_ok(n, gaudium::engine::MAX_EMBED_LANES)
                        })
                        .ok_or_else(|| {
                            format!(
                                "invalid --parallel '{s}' (1 to {} lanes, or <id>=<N>)",
                                gaudium::engine::MAX_EMBED_LANES
                            )
                        })?;
                }
            }
            "--max-choices" => {
                let s = next_val(&mut i, "--max-choices")?;
                max_choices = s
                    .parse()
                    .ok()
                    .filter(|&n| gaudium::verified::ch_n_ok(n, gaudium::server::MAX_CHOICES))
                    .ok_or_else(|| {
                        format!(
                            "invalid --max-choices '{s}' (1 to {} choices)",
                            gaudium::server::MAX_CHOICES
                        )
                    })?;
            }
            "--cache-ram" => {
                // GiB, whole or decimal ("8", "0.5"); 0 turns the host tier off
                let s = next_val(&mut i, "--cache-ram")?;
                let gib: f64 = s
                    .parse()
                    .ok()
                    .filter(|g: &f64| g.is_finite() && *g >= 0.0)
                    .ok_or_else(|| format!("invalid --cache-ram '{s}' (GiB, 0 = off)"))?;
                cache_ram_bytes = Some((gib * (1u64 << 30) as f64) as u64);
            }
            "--response-store" => {
                let s = next_val(&mut i, "--response-store")?;
                response_store.entries = s
                    .parse()
                    .map_err(|_| format!("invalid --response-store '{s}' (responses, 0 = off)"))?;
            }
            "--response-store-mb" => {
                let s = next_val(&mut i, "--response-store-mb")?;
                response_store.bytes = s
                    .parse::<u64>()
                    .ok()
                    .and_then(|mb| mb.checked_mul(1 << 20))
                    .ok_or_else(|| format!("invalid --response-store-mb '{s}' (MiB)"))?;
            }
            "--queue-config" => {
                queue_config = Some(PathBuf::from(next_val(&mut i, "--queue-config")?))
            }
            "--api-key" => api_key = Some(next_val(&mut i, "--api-key")?),
            "--a2ui" => a2ui = true,
            "--ghost-drafts" => ghost_drafts = true,
            "--a2ui-prompt" => {
                a2ui_prompt = Some(PathBuf::from(next_val(&mut i, "--a2ui-prompt")?))
            }
            "--tls-cert" => tls_cert = Some(PathBuf::from(next_val(&mut i, "--tls-cert")?)),
            "--tls-key" => tls_key = Some(PathBuf::from(next_val(&mut i, "--tls-key")?)),
            "--tls-http" => {
                use gaudium::core::listener::PlainHttpMode as M;
                let s = next_val(&mut i, "--tls-http")?;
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
                let s = next_val(&mut i, "--hsts-max-age")?;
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
                let s = next_val(&mut i, "--http-max-header-kb")?;
                http_head.bytes = s
                    .parse::<usize>()
                    .ok()
                    .filter(|n| (1..=1024).contains(n))
                    .ok_or_else(|| format!("invalid --http-max-header-kb '{s}' (1 to 1024 KiB)"))?
                    * 1024;
            }
            "--http-max-headers" => {
                let s = next_val(&mut i, "--http-max-headers")?;
                http_head.lines = s
                    .parse()
                    .ok()
                    .filter(|n| (1..=10_000).contains(n))
                    .ok_or_else(|| format!("invalid --http-max-headers '{s}' (1 to 10000)"))?;
            }
            "--mcp-proxy" => mcp_proxy.enabled = true,
            "--mcp-proxy-allow" => mcp_proxy
                .allow
                .push(next_val(&mut i, "--mcp-proxy-allow")?),
            "--mcp-proxy-allow-private" => mcp_proxy
                .allow_private
                .push(next_val(&mut i, "--mcp-proxy-allow-private")?),
            "--server-name" => mcp_proxy
                .server_names
                .push(next_val(&mut i, "--server-name")?),
            "--mcp-proxy-max-mb" => {
                let s = next_val(&mut i, "--mcp-proxy-max-mb")?;
                mcp_proxy.max_response_mb = s
                    .parse()
                    .map_err(|_| format!("invalid --mcp-proxy-max-mb '{s}'"))?;
            }
            "--mcp-proxy-timeout" => {
                let s = next_val(&mut i, "--mcp-proxy-timeout")?;
                mcp_proxy.idle_timeout_s = s
                    .parse()
                    .map_err(|_| format!("invalid --mcp-proxy-timeout '{s}'"))?;
            }
            "--mcp-proxy-ca" => {
                mcp_proxy.ca_file = Some(PathBuf::from(next_val(&mut i, "--mcp-proxy-ca")?))
            }
            "--pdf-max-mb" => {
                let s = next_val(&mut i, "--pdf-max-mb")?;
                pdf.max_bytes = s
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| (1..=4096).contains(&n))
                    .ok_or_else(|| format!("invalid --pdf-max-mb '{s}' (MiB, 1 to 4096)"))?
                    << 20;
            }
            "--pdf-max-pages" => {
                let s = next_val(&mut i, "--pdf-max-pages")?;
                pdf.max_pages = s
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| (1..=1_000_000).contains(&n))
                    .ok_or_else(|| format!("invalid --pdf-max-pages '{s}' (1 to 1000000)"))?;
            }
            "--pdf-max-inflate-mb" => {
                let s = next_val(&mut i, "--pdf-max-inflate-mb")?;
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
                let s = next_val(&mut i, "--pdf-max-heap-mb")?;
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
                let s = next_val(&mut i, "--pdf-max-docs")?;
                pdf.max_docs = s
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| (1..=100_000).contains(&n))
                    .ok_or_else(|| format!("invalid --pdf-max-docs '{s}' (1 to 100000)"))?;
            }
            "--pdf-max-forms" => {
                let s = next_val(&mut i, "--pdf-max-forms")?;
                pdf.max_forms = s
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| (1..=100_000_000).contains(&n))
                    .ok_or_else(|| format!("invalid --pdf-max-forms '{s}' (1 to 100000000)"))?;
            }
            "--pdf-max-work" => {
                let s = next_val(&mut i, "--pdf-max-work")?;
                pdf.max_work = s
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| (1..=10_000_000_000).contains(&n))
                    .ok_or_else(|| format!("invalid --pdf-max-work '{s}' (1 to 10000000000)"))?;
            }
            "--verbose" => verbose = true,
            "--debug-endpoints" => debug_endpoints = true,
            "--xray" => xray = true,
            "--files-dir" => files_dir = Some(PathBuf::from(next_val(&mut i, "--files-dir")?)),
            "--files-quota-gb" => {
                files_quota_gb = Some(parse_amount(
                    &next_val(&mut i, "--files-quota-gb")?,
                    "--files-quota-gb",
                )?)
            }
            "--files-max-mb" => {
                files_max_mb = Some(parse_amount(
                    &next_val(&mut i, "--files-max-mb")?,
                    "--files-max-mb",
                )?)
            }
            "--files-max-count" => {
                let s = next_val(&mut i, "--files-max-count")?;
                files_max_count = Some(
                    s.parse()
                        .ok()
                        .filter(|&n| n > 0)
                        .ok_or_else(|| format!("invalid --files-max-count '{s}' (at least 1)"))?,
                );
            }
            "--files-max-uploads" => {
                let s = next_val(&mut i, "--files-max-uploads")?;
                files_max_uploads = Some(
                    s.parse()
                        .ok()
                        .filter(|n| (1..=4096).contains(n))
                        .ok_or_else(|| format!("invalid --files-max-uploads '{s}' (1 to 4096)"))?,
                );
            }
            "--files-min-rate-kb" => {
                let s = next_val(&mut i, "--files-min-rate-kb")?;
                files_min_rate_kb = Some(
                    s.parse()
                        .ok()
                        .filter(|&n| n <= 1 << 20)
                        .ok_or_else(|| {
                            format!("invalid --files-min-rate-kb '{s}' (0 to 1048576 KiB/s)")
                        })?,
                );
            }
            "--batch-dir" => batch_dir = Some(PathBuf::from(next_val(&mut i, "--batch-dir")?)),
            "--batch-quota-gb" => {
                batch_quota_gb = Some(parse_amount(&next_val(&mut i, "--batch-quota-gb")?, "--batch-quota-gb")?)
            }
            "--batch-max-mb" => {
                batch_max_mb = Some(parse_amount(&next_val(&mut i, "--batch-max-mb")?, "--batch-max-mb")?)
            }
            "--batch-max-requests" => {
                let s = next_val(&mut i, "--batch-max-requests")?;
                batch_max_requests = Some(
                    s.parse()
                        .ok()
                        .filter(|n| (1..=1_000_000).contains(n))
                        .ok_or_else(|| format!("invalid --batch-max-requests '{s}' (1 to 1000000)"))?,
                );
            }
            "--batch-keep-days" => {
                let s = next_val(&mut i, "--batch-keep-days")?;
                batch_keep_days = Some(
                    s.parse()
                        .ok()
                        .filter(|n| (1..=3650).contains(n))
                        .ok_or_else(|| format!("invalid --batch-keep-days '{s}' (1 to 3650)"))?,
                );
            }
            other => return Err(format!("unknown --serve flag '{other}'")),
        }
        i += 1;
    }
    // Finish checking the selected generation mode before the front
    // options create directories or install process-wide settings.
    let dfusion = df_args.finish()?;
    if mock_speed.is_some() && !mock_engine {
        return Err("--mock-speed needs --mock-engine".into());
    }
    if mock_engine && build_cache {
        return Err("--mock-engine compiles nothing: it cannot be combined with --build-cache".into());
    }
    if dfusion.is_some() && (build_cache || mock_engine) {
        return Err("DFusion needs a live generation engine".into());
    }
    turn.command()?;

    if models.is_empty() {
        if let Ok(m) = env::var("GAUDIUM_MODEL") {
            if !m.is_empty() {
                models.push(parse_model_arg(&m));
            }
        }
    }
    // A routed server checks each selected Qwen4 alias itself.
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if gaudium::engine::qwen4::direct::prefill_commit_asked()?
        && direct_h6.is_none()
    {
        return Err("GAUDIUM_Q4_DIRECT_PREFILL_COMMIT=1 requires --q4-direct".into());
    }
    if direct_h6.is_none() && (!direct_models.is_empty() || direct_nic.is_some() || direct_plan.is_some() || direct_reader.is_some()) {
        return Err("Direct-SCAL server options require --q4-direct".into());
    }
    if mg_h6.is_none() && !mg_models.is_empty() {
        return Err("--mg-direct-model requires --mg-direct".into());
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

    let cache_trim = match cache_max_gb {
        None => {
            if cache_keep_days.is_some() || cache_trim_every.is_some() {
                return Err("--cache-keep-days and --cache-trim-every need --cache-max-gb".into());
            }
            None
        }
        Some(gb) => {
            let dir = if no_cache {
                None
            } else {
                cache_dir
                    .clone()
                    .or_else(|| RecipeCache::from_env().root().map(Path::to_path_buf))
            };
            let dir = dir.ok_or(
                "--cache-max-gb needs the recipe cache on (--cache-dir or GAUDIUM_RECIPE_CACHE, \
                 without --no-cache)",
            )?;
            let keep = cache_keep_days.unwrap_or(recipe_trim::DEFAULT_KEEP_DAYS);
            let every = cache_trim_every.unwrap_or(recipe_trim::DEFAULT_TRIM_EVERY_MIN);
            Some(recipe_trim::ServerTrim {
                dir,
                opts: recipe_trim::TrimOptions::from_gib_days(gb, keep, false)?,
                every: std::time::Duration::from_secs(every.saturating_mul(60)),
            })
        }
    };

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
    // TODO(rusty-bends-overhaul): reject missing kernels and incompatible queue options
    // before applying global settings or installing the profiler template.
    let direct_front = turn.begin_with_flags(&serve_flags)?;
    if let Some(limit) = stop_limit {
        gaudium::engine::direct_left::set_stop_limit(limit);
    }

    if !profile.is_empty() {
        // as for --generate: the template before the device opens (the batched lane recipes
        // compile in the process, the others load from the recipe cache)
        gaudium::synapse::profiler::setup_env()?;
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
        recipe_preparation,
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
        cache_trim,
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
    let (q3_nic, [mg_nic, g4_nic, ik2_nic, nc_nic]) = gaudium::observatory::stock_profiles(stock_nic, q3_nic, q3_h6.is_some(), [mg_h6.is_some(), g4_h6.is_some(), ik2_h6.is_some(), nc_h6.is_some()])?;
    // The image pipeline samples host residuals. It sends no observer commands.
    if image_service {
        if gaudium::nic::options::get().any() || gaudium::prompt_store::config().is_some() {
            return Err("image aliases do not support decoder taps or a prompt store".into());
        }
    } else {
        gaudium::observatory::validate_targets(&[
            (direct_h6.is_some(), direct_nic.is_some()),
            (q3_h6.is_some(), q3_nic.is_some()),
            (mg_h6.is_some(), mg_nic.is_some()),
            (g4_h6.is_some(), g4_nic.is_some()),
            (ik2_h6.is_some(), ik2_nic.is_some()),
        ])?;
    }
    match (card_telemetry, card_telemetry_device) {
        (Some(v), dev) => gaudium::server::telemetry::configure(
            gaudium::server::telemetry::SourceSpec::parse(&v, dev.unwrap_or(0))?,
        ),
        (None, Some(_)) => return Err("--card-telemetry-device needs --card-telemetry".into()),
        (None, None) => {}
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if image_service {
        if !direct_front || cfg.dfusion.is_some() {
            return Err("image serving requires stock Direct-SCAL without global runtime overrides".into());
        }
        if mock_engine.is_some() || build_cache || step_prefill {
            return Err("image serving requires a real Direct owner without recipe or step modes".into());
        }
        if image_only {
            return gaudium::server::images::serve(cfg, &serve_flags);
        }
        if q3_h6.is_some() && q3_models.is_empty() || direct_h6.is_some() && direct_models.is_empty() {
            return Err("name the Direct chat aliases on a mixed image listener".into());
        }
    }
    // The standalone DFusion spelling selects the same isolated owner and
    // request protocol as an explicitly routed alias, even without NIC taps. So does standalone
    // Qwen4, except with a schedule or reader of the diagnostic one-row engine.
    let q4_alias = direct_h6.is_some() && !step_prefill && !build_cache && matches!(
        (direct_reader.as_deref(), direct_plan.as_deref()), (None, None) | (Some("reports"), Some("token")));
    if (cfg.dfusion.is_some() || q4_alias) && cfg.models.len() == 1
        && q3_models.is_empty() && direct_models.is_empty() && mg_models.is_empty()
    {
        let id = &cfg.models[0].id;
        match (q3_h6.is_some(), direct_h6.is_some(), mg_h6.is_some()) {
            (true, false, false) => q3_models.push(id.clone()),
            (false, true, false) => direct_models.push(id.clone()),
            (false, false, true) => mg_models.push(id.clone()),
            (false, false, false) => {}
            _ => return Err("select one Direct backend per model".into()),
        }
    }
    let direct_ids = [&q3_models, &direct_models, &mg_models, &g4_models, &ik2_models].map(|ids| ids.as_slice()).concat();
    gaudium::weight_patch::options().validate_server(&cfg.models, &direct_ids, cfg.mock_engine.is_some(), build_cache)?;
    if mg_h6.is_some() && mg_models.is_empty() {
        return Err("select the Muse Glimmer alias with --mg-direct-model".into());
    }
    if g4_h6.is_some() == g4_models.is_empty() && (g4_h6.is_some() || !g4_models.is_empty()) {
        return Err("Use --g4-direct and --g4-direct-model together for routed service".into());
    }
    if ik2_h6.is_some() == ik2_models.is_empty() {
        return Err("Use --ik2-direct and --ik2-direct-model together for routed service".into());
    }
    if nc_h6.is_some() == nc_models.is_empty() && (nc_h6.is_some() || !nc_models.is_empty()) {
        return Err("Use --nemochonk-direct and --nemochonk-direct-model together for routed service".into());
    }
    for id in [&q3_models, &direct_models, &mg_models, &g4_models, &ik2_models, &nc_models].into_iter().flatten() {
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
    if !q3_models.is_empty() || !direct_models.is_empty() || !mg_models.is_empty() || !g4_models.is_empty() || !ik2_models.is_empty() || !nc_models.is_empty() {
        if !serve_flags.contains(&"--serve") || build_cache || step_prefill {
            return Err("Direct aliases require --serve without recipe builds or step comparisons".into());
        }
        if q3_h6.is_some() == q3_models.is_empty() {
            return Err("Use --q3-direct and --q3-direct-model together for routed service".into());
        }
        if direct_h6.is_some() == direct_models.is_empty() {
            return Err("Use --q4-direct and --q4-direct-model together for routed service".into());
        }
        if mg_h6.is_some() == mg_models.is_empty() {
            return Err("Use --mg-direct and --mg-direct-model together for routed service".into());
        }
        return gaudium::server::run_routed_server(
            cfg,
            [
                q3_h6.map(|h6| gaudium::server::DirectAliases { ids: &q3_models, h6, profile: q3_nic }),
                direct_h6.map(|h6| gaudium::server::DirectAliases {
                    ids: &direct_models,
                    h6: PathBuf::from(h6),
                    profile: direct_nic.map(PathBuf::from),
                }),
                mg_h6.map(|h6| gaudium::server::DirectAliases { ids: &mg_models, h6, profile: mg_nic }),
                g4_h6.map(|h6| gaudium::server::DirectAliases { ids: &g4_models, h6, profile: g4_nic }),
                ik2_h6.map(|h6| gaudium::server::DirectAliases { ids: &ik2_models, h6, profile: ik2_nic }),
                nc_h6.map(|h6| gaudium::server::DirectAliases { ids: &nc_models, h6, profile: nc_nic }),
            ],
            direct_reader.as_deref(),
            direct_plan.as_deref(),
        );
    }
    if let Some(h6) = q3_h6 {
        if build_cache || step_prefill || direct_h6.is_some() || !direct_front || !args.first().is_some_and(|a| a == "--serve") {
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
            cfg, &serve_flags, PathBuf::from(h6), direct_nic.map(PathBuf::from),
            direct_reader.as_deref(), direct_plan.as_deref(),
        );
    }
    if step_prefill {
        return gaudium::server::run_step_server(cfg, &serve_flags);
    }
    // `--serve ... --build-cache`: compile the served models' recipes without the card, then exit
    if build_cache {
        return gaudium::server::build_cache(&cfg, &build_cache_only);
    }
    run_server(cfg)
}


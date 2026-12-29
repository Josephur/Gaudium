//! Standalone CLI utility commands (inspect, compare, tokenize, calibrate, pack, smoke, embed, self-check).

use std::collections::BTreeMap;
use std::env;
use std::path::{Path, PathBuf};
use std::process;
use std::sync::Arc;

use gaudium::core::budget::{advertised_served_ctx, SequenceBudget};
use gaudium::core::hbm::{check_hbm_fit, usable_hbm_bytes, HbmLedgerGuard};
use gaudium::core::kv_pool::{BlockPoolTracker, BLOCKS_PER_SLAB, BLOCK_BYTES};
use gaudium::core::lifecycle::{DeviceGuard, ExpertSlotGuard, RecipeGuard, RequestGuard};
use gaudium::core::shapes::{validate_gdn, validate_gqa, validate_hidden};
use gaudium::engine::fp8_graph::{MeasuresScales, WeightPrecision};
use gaudium::engine::fp8_pack::{default_fp8_dir, ACT_TABLE_FILE};
use gaudium::engine::qwen3::{Qwen3Config, Qwen3GenParams, KV_CHUNK};
use gaudium::engine::{load_engine, GenEngine};
use gaudium::fp8::{bf16_to_f32, f32_to_bf16_rne, load_act_sites, store_act_scales};
use gaudium::model_spec::ModelSpec;
use gaudium::safetensors::SafetensorsStore;
use gaudium::synapse::device::HpuDevice;
use gaudium::synapse::ffi::{SynDataType, SynapseApi};
use gaudium::synapse::graph::GraphBuilder;
use gaudium::synapse::recipe_cache::RecipeCache;
use gaudium::synapse::recipe_trim;
use gaudium::verified::{DevEvent, HbmCat, ReqEvent};

use super::options::parse_amount;

/// `gaudium --vision-suite <suite.json> [options] [-- <generate options>]`.
pub(super) fn run_vision_suite(args: &[String], turn: &mut super::turn::Turn) -> Result<bool, String> {
    use gaudium::vision::suite::{run, SuiteOptions};
    let mut o = SuiteOptions::default();
    let mut suite = None;
    let mut out: Option<PathBuf> = None;
    let mut i = 0usize;
    while i < args.len() {
        let next = |i: &mut usize, name: &str| -> Result<String, String> {
            *i += 1;
            args.get(*i)
                .cloned()
                .ok_or_else(|| format!("missing value for {name}"))
        };
        if turn.reads(args, i) {
            return Ok(true);
        }
        match args[i].as_str() {
            "--help" | "-h" => {}
            "--vision-suite" => {
                if suite.replace(PathBuf::from(next(&mut i, "--vision-suite")?)).is_some() {
                    return Err("give --vision-suite once".into());
                }
            }
            "--models" => o.models_dir = Some(PathBuf::from(next(&mut i, "--models")?)),
            "--kernels" => o.kernels = Some(PathBuf::from(next(&mut i, "--kernels")?)),
            "--cache-dir" => o.cache_dir = Some(PathBuf::from(next(&mut i, "--cache-dir")?)),
            "--out" => out = Some(PathBuf::from(next(&mut i, "--out")?)),
            "--only" => o.only.push(next(&mut i, "--only")?),
            "--build-cache" => o.build_cache = true,
            "--" => {
                o.extra = args[i + 1..].to_vec();
                break;
            }
            other => return Err(format!("unknown --vision-suite option '{other}'")),
        }
        i += 1;
    }
    // The options for `--generate` are read before anything starts. A request for help among
    // them is one for the suite, and no row could run with what their parser refuses.
    let handed_on = super::turn::Turn::forwarded(|turn| super::generate::run_generate(&o.extra, turn));
    if handed_on.map_err(|e| format!("after --: {e}"))? {
        return Ok(true);
    }
    o.suite = suite
        .filter(|path| !path.as_os_str().is_empty())
        .ok_or_else(|| "--vision-suite <suite.json>".to_string())?;
    turn.begin()?;
    o.out_dir = out.unwrap_or_else(|| {
        std::env::temp_dir().join(format!("gaudium-vision-suite-{}", process::id()))
    });
    run(&o)
}

/// `--compare-weights`: prints the report; `Ok(true)` when the two sources are identical.
pub(super) fn compare_weights(a: &Path, b: &Path, parts: &[String]) -> Result<bool, String> {
    use gaudium::weight_compare as wc;
    let t0 = std::time::Instant::now();
    let sa = wc::open_source(a)?;
    let sb = wc::open_source(b)?;
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get()).min(16);
    let r = wc::compare(&sa, &sb, parts, threads)?;
    println!(
        "{}",
        r.render(&a.display().to_string(), &b.display().to_string(), 40)
    );
    eprintln!(
        "[gaudium] compare-weights: {:.1} s on {threads} threads",
        t0.elapsed().as_secs_f64()
    );
    Ok(r.identical())
}

pub(super) fn inspect_model(dir: &Path) -> Result<(), String> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    if dir.join("model_index.json").is_file() {
        let image = gaudium::engine::qwen_image::Model::open(dir, WeightPrecision::Auto)?;
        println!("Qwen-Image 2.1, {} steps, {}, generation HBM {} bytes", image.steps(), image.precision(), image.generation_hbm()?);
        return Ok(());
    }
    if gaudium::gguf::looks_like_gguf(dir) {
        println!("{}", gaudium::gguf::inspect::inspect(dir).map_err(|e| e.to_string())?);
        return Ok(());
    }
    let cfg_path = dir.join("config.json");
    let spec = ModelSpec::from_config_file(&cfg_path).map_err(|e| e.to_string())?;
    spec.validate().map_err(|e| e.to_string())?;
    let store = SafetensorsStore::open(dir).map_err(|e| e.to_string())?;
    println!(
        "OK: {:?} ({}) — hidden={}, vocab={}, layers={} (full_attn={}), heads={}/{}, dh={}, fp8={}, vision={}, tensors={}",
        spec.family,
        spec.architecture,
        spec.hidden,
        spec.vocab,
        spec.n_layers,
        spec.n_full_attention_layers(),
        spec.n_heads,
        spec.n_kv_heads,
        spec.head_dim,
        spec.fp8_quantized,
        spec.has_vision,
        store.len()
    );
    Ok(())
}


pub(super) fn run_tokenize(dir: &Path, text: &str) -> Result<(), String> {
    let tok = gaudium::model_text::ModelText::open(dir)?.tokenizer()?;
    super::tokens::print_tokenization(&tok, text);
    Ok(())
}


/// FP8 calibration pass: prefill of every given prompt on the BF16 graphs, recording the amax of
/// each GEMM input site, then one table of static power-of-two activation scales.
pub(super) fn run_fp8_calibrate(args: &[String], turn: &mut super::turn::Turn) -> Result<(), String> {
    let mut model_dir: Option<PathBuf> = env::var_os("GAUDIUM_MODEL").map(PathBuf::from);
    let mut kernels_dir: Option<PathBuf> = env::var_os("GAUDIUM_KERNELS").map(PathBuf::from);
    let mut id_files: Vec<String> = Vec::new();
    let mut text_files: Vec<String> = Vec::new();
    let mut out: Option<PathBuf> = None;
    let mut max_ctx = KV_CHUNK;
    let mut cache_dir: Option<PathBuf> = None;
    let mut no_cache = false;
    let mut verbose = false;
    // the Direct engine that measures, and its coefficients
    let mut direct: Option<(String, PathBuf)> = None;
    let mut check: Option<PathBuf> = None;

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
        match flag {
            "--help" | "-h" => {}
            "--fp8-calibrate" => {}
            "--mg-direct" | "--q3-direct" | "--g4-direct" | "--q4-direct" => {
                if direct.replace((flag.to_string(), next_val(&mut i, flag)?.into())).is_some() {
                    return Err("name one Direct engine, once".into());
                }
            }
            "--check" => check = Some(next_val(&mut i, "--check")?.into()),
            "--model" => model_dir = Some(PathBuf::from(next_val(&mut i, "--model")?)),
            "--kernels" => kernels_dir = Some(PathBuf::from(next_val(&mut i, "--kernels")?)),
            "--prompt-ids-file" => id_files.push(next_val(&mut i, "--prompt-ids-file")?),
            "--prompt-file" => text_files.push(next_val(&mut i, "--prompt-file")?),
            "--out" => out = Some(PathBuf::from(next_val(&mut i, "--out")?)),
            "--max-ctx" => {
                max_ctx = next_val(&mut i, "--max-ctx")?
                    .parse()
                    .map_err(|_| "invalid --max-ctx".to_string())?;
            }
            "--cache-dir" => cache_dir = Some(PathBuf::from(next_val(&mut i, "--cache-dir")?)),
            "--no-cache" => no_cache = true,
            "--verbose" | "-v" => verbose = true,
            other => return Err(format!("unknown --fp8-calibrate argument '{other}'")),
        }
        i += 1;
    }
    turn.command()?;
    let model_dir =
        model_dir.ok_or_else(|| "missing --model <dir> (or GAUDIUM_MODEL env var)".to_string())?;
    // Direct Muse Glimmer has a place of its own to look when no directory is named.
    let kernels_dir = match (kernels_dir, &direct) {
        (Some(d), _) => d,
        (None, Some((f, _))) if f == "--mg-direct" => PathBuf::new(),
        (None, _) => {
            return Err("missing --kernels <dir> (or GAUDIUM_KERNELS env var)".to_string())
        }
    };
    if check.is_some() && out.is_some() {
        return Err("--check measures a table and writes none: leave --out away".into());
    }
    let out = out.unwrap_or_else(|| default_fp8_dir(&model_dir).join(ACT_TABLE_FILE));
    let q3_direct = direct.as_ref().is_some_and(|(flag, _)| flag == "--q3-direct");
    let source = (q3_direct && check.is_none())
        .then(|| gaudium::engine::fp8_pack::Q3Source::of(&model_dir))
        .transpose().map_err(|e| format!("identify calibration checkpoint: {e}"))?;
    // the table the new measurement is held against: read before any card time
    let read = |path: &Path| {
        if q3_direct || direct.is_none() {
            gaudium::engine::fp8_pack::read_q3_sites(path, &model_dir)
        } else {
            load_act_sites(path)
        }
    };
    let known = match &check {
        Some(path) => Some((path.clone(), read(path).map_err(|e| format!("read --check {}: {e}", path.display()))?)),
        None => read(&out).ok().map(|t| (out.clone(), t)),
    };
    if check.is_some() && known.as_ref().is_some_and(|(_, t)| t.0.is_empty()) {
        return Err("the --check table has no scales".into());
    }

    // Validate the requested table before installing process-wide options.
    turn.begin()?;
    // (without texts of the caller: our own)
    let own = if id_files.is_empty() && text_files.is_empty() { gaudium::engine::first_scales::texts() } else { vec![] };
    let (prompts, framing) = calibration_prompts(&model_dir, &id_files, &text_files, own)?;

    let mut cfg = Qwen3Config::new(model_dir, kernels_dir);
    cfg.max_ctx = calibration_ctx(max_ctx, &prompts);
    cfg.cache_dir = cache_dir;
    cfg.no_cache = no_cache;
    cfg.verbose = verbose;
    cfg.precision = WeightPrecision::Bf16;
    cfg.fp8_calibrate = true;

    gaudium::signals::install();
    let mut engine: Box<dyn MeasuresScales> = match &direct {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        Some((flag, h6)) => match flag.as_str() {
            "--mg-direct" => Box::new(gaudium::engine::muse_glimmer::direct::load(&cfg, h6, None)?),
            "--g4-direct" => gaudium::engine::gemma4::direct::calibrate(&cfg, h6)?,
            "--q4-direct" => {
                use gaudium::engine::qwen4::direct::{load_with_options, Options};
                Box::new(load_with_options(&cfg, h6, None, Options::TOKEN)?)
            }
            _ => Box::new(gaudium::engine::qwen3::direct::load(&cfg, h6, None, false)?),
        },
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        Some(_) => return Err("the Direct engines require Linux x86-64".into()),
        None => Box::new(load_engine(&cfg)?),
    };
    let mut rows = 0usize;
    for (name, ids) in &prompts {
        if gaudium::signals::term_requested() {
            return Err("cancelled before every prompt was measured: no table written".into());
        }
        let report = engine.measure(ids, gaudium::signals::term_flag())?;
        if report.stopped_by_cancel {
            return Err("cancelled before every prompt was measured: no table written".into());
        }
        rows += ids.len();
        report_fp8_calibration_progress(name, ids.len(), report.ttft_ms);
    }
    let measured = engine
        .measured()
        .ok_or_else(|| "this model's engine has no FP8 calibration pass".to_string())?;
    let table = measured.table();
    if table.is_empty() {
        return Err("calibration measured no site (prompts of one token run no prefill)".into());
    }
    if let Some((path, (known, in_bf16))) = &known {
        let (mut clips, missing) = measured.against(known);
        // a site that stays in BF16 has no scale to clip at
        clips.retain(|c| !in_bf16.contains(&c.site));
        let lost = clips.iter().filter(|c| c.any()).count();
        for c in clips.iter().filter(|c| verbose || c.any()) {
            println!("[calibrate] {}: {} of {} values clip at k={} (largest {}, table {})", c.site, c.clipped, c.values, c.scale.k, c.amax, c.scale.amax);
        }
        println!("[calibrate] {}: {lost} of {} sites clip on these texts, {} measured sites have no scale", path.display(), clips.len(), missing.len());
        if check.is_some() {
            return if lost == 0 && missing.is_empty() { Ok(()) } else { Err("the table does not fit these texts: calibrate again with texts like them".into()) };
        }
    }
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    }
    let kept = measured.kept();
    match source {
        Some(source) => source.store(&cfg.model_dir, &out, &table, &kept, &framing),
        None => store_act_scales(&out, &table, &kept, &framing),
    }.map_err(|e| format!("write {}: {e}", out.display()))?;
    if verbose {
        for (site, a) in &table {
            gaudium::engine::direct_left::tell(format_args!("[calibrate] {site} k={} amax={} rms={} lost={:.4}", a.k, a.amax, a.rms, measured.lost(site)));
        }
    }
    for site in &kept {
        println!("[calibrate] {site}: the scale for its largest value ({}) turns {:.0} % of the others into zero: the layer's feed-forward block stays in BF16", table[site].amax, 100.0 * measured.lost(site));
    }
    let (kmin, kmax) = table.values().fold((i32::MAX, i32::MIN), |(lo, hi), a| {
        (lo.min(a.k), hi.max(a.k))
    });
    println!(
        "FP8 CALIBRATION OK: {} sites from {} prompts ({} rows), k in [{kmin}, {kmax}] -> {}",
        table.len(),
        prompts.len(),
        rows,
        out.display()
    );
    Ok(())
}

/// K/V calibration pass: a cold prefill of every given prompt on BF16 caches, after each of which
/// the trunk's caches are read back for their per-head maxima (`core/kv_cache.rs`); writes the
/// table an `--kv-cache fp8` load builds its scale tables from.
pub(super) fn run_kv_calibrate(args: &[String], turn: &mut super::turn::Turn) -> Result<(), String> {
    let mut model_dir: Option<PathBuf> = env::var_os("GAUDIUM_MODEL").map(PathBuf::from);
    let mut kernels_dir: Option<PathBuf> = env::var_os("GAUDIUM_KERNELS").map(PathBuf::from);
    let mut id_files: Vec<String> = Vec::new();
    let mut text_files: Vec<String> = Vec::new();
    let mut out: Option<PathBuf> = None;
    let mut max_ctx: Option<u64> = None;
    let mut precision = WeightPrecision::Auto;
    let mut fp8_act: Option<PathBuf> = None;
    let mut fp8_cache: Option<PathBuf> = None;
    let mut cache_dir: Option<PathBuf> = None;
    let mut no_cache = false;
    let mut verbose = false;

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
        match flag {
            "--help" | "-h" => {}
            "--kv-calibrate" => {}
            "--model" => model_dir = Some(PathBuf::from(next_val(&mut i, "--model")?)),
            "--kernels" => kernels_dir = Some(PathBuf::from(next_val(&mut i, "--kernels")?)),
            "--prompt-ids-file" => id_files.push(next_val(&mut i, "--prompt-ids-file")?),
            "--prompt-file" => text_files.push(next_val(&mut i, "--prompt-file")?),
            "--out" => out = Some(PathBuf::from(next_val(&mut i, "--out")?)),
            "--max-ctx" => {
                max_ctx = Some(
                    next_val(&mut i, "--max-ctx")?
                        .parse()
                        .map_err(|_| "invalid --max-ctx".to_string())?,
                );
            }
            "--precision" => {
                let s = next_val(&mut i, "--precision")?;
                precision = WeightPrecision::parse(&s).ok_or_else(|| {
                    format!("invalid --precision '{s}' (auto, bf16, fp8, fp8-all, hybrid-moe-fp8, lbf16)")
                })?;
            }
            "--fp8-act" => fp8_act = Some(PathBuf::from(next_val(&mut i, "--fp8-act")?)),
            "--fp8-cache" => fp8_cache = Some(PathBuf::from(next_val(&mut i, "--fp8-cache")?)),
            "--cache-dir" => cache_dir = Some(PathBuf::from(next_val(&mut i, "--cache-dir")?)),
            "--no-cache" => no_cache = true,
            "--verbose" | "-v" => verbose = true,
            other => return Err(format!("unknown --kv-calibrate argument '{other}'")),
        }
        i += 1;
    }
    turn.begin()?;
    let model_dir =
        model_dir.ok_or_else(|| "missing --model <dir> (or GAUDIUM_MODEL env var)".to_string())?;
    let kernels_dir = kernels_dir
        .ok_or_else(|| "missing --kernels <dir> (or GAUDIUM_KERNELS env var)".to_string())?;
    let out = out.unwrap_or_else(|| gaudium::core::kv_cache::default_table_path(&model_dir));
    let (prompts, framing) = calibration_prompts(&model_dir, &id_files, &text_files, vec![])?;
    if prompts.is_empty() {
        return Err("--kv-calibrate needs at least one --prompt-ids-file or --prompt-file".into());
    }

    let mut cfg = Qwen3Config::new(model_dir.clone(), kernels_dir);
    cfg.max_ctx = calibration_ctx(max_ctx.unwrap_or(0), &prompts);
    cfg.cache_dir = cache_dir;
    cfg.no_cache = no_cache;
    cfg.verbose = verbose;
    cfg.precision = precision;
    cfg.fp8_act = fp8_act;
    cfg.fp8_cache = fp8_cache;
    cfg.kv_calibrate = true;

    gaudium::signals::install();
    let mut engine: Box<dyn GenEngine> = load_engine(&cfg)?;
    let params = Qwen3GenParams {
        max_new: 1,
        stop_on_eos: false,
        cache_prompt: false,
        ..Qwen3GenParams::default()
    };
    let mut rows = 0usize;
    for (name, ids) in &prompts {
        if gaudium::signals::term_requested() {
            return Err("cancelled before every prompt was measured: no table written".into());
        }
        let report = engine.generate_cancellable(
            ids,
            &params,
            Some(gaudium::signals::term_flag()),
            &mut |_| {},
        )?;
        if report.stopped_by_cancel {
            return Err("cancelled before every prompt was measured: no table written".into());
        }
        engine.kv_measure(ids.len() as u64)?;
        rows += ids.len();
        eprintln!(
            "[kv-calibrate] {name}: {} prompt tokens, prefill {:.1} ms",
            ids.len(),
            report.ttft_ms
        );
    }
    let mut table = engine
        .kv_calibration()
        .ok_or_else(|| "this model's engine has no K/V calibration pass".to_string())?;
    let model_name = model_dir
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default();
    table.notes.push(format!(
        "model {model_name}, {} prompts, {rows} rows, weights {:?}",
        prompts.len(),
        precision
    ));
    table.note_texts(&framing);
    table.store(&out)?;
    if verbose {
        for (l, a) in &table.layers {
            eprintln!("[kv-calibrate] layer {l}: K {:?} V {:?}", a.k, a.v);
        }
    }
    println!(
        "KV CALIBRATION OK: {} layers from {} prompts ({} rows) -> {}",
        table.layers.len(),
        prompts.len(),
        rows,
        out.display()
    );
    Ok(())
}

/// The context of a calibration run: `asked` positions, or as many as its longest prompt needs, with
/// one generated token and the engine's reserve, in whole chunks.
// TODO(rusty-bends-overhaul): every prompt of a calibration is admitted by its context.
pub(super) fn calibration_ctx(asked: u64, prompts: &[(String, Vec<i32>)]) -> u64 {
    let longest = prompts.iter().map(|(_, ids)| ids.len() as u64).max().unwrap_or(1);
    asked.max(gaudium::core::budget::ctx_for_prompt(longest)).next_multiple_of(KV_CHUNK)
}

/// The prompts of a calibration run: token-id files as they are and text files as requests
/// (`ModelText::request_ids`), each with the path it came from, and how they were framed.
fn calibration_prompts(
    model_dir: &Path,
    id_files: &[String],
    text_files: &[String],
    mut texts: Vec<(String, String)>,
) -> Result<(Vec<(String, Vec<i32>)>, String), String> {
    let mut prompts: Vec<(String, Vec<i32>)> = Vec::new();
    let mut framing = std::collections::BTreeSet::new();
    for path in id_files {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("read --prompt-ids-file {path}: {e}"))?;
        let ids = raw
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|s| !s.trim().is_empty())
            .map(|s| {
                s.trim()
                    .parse::<i32>()
                    .map_err(|_| format!("invalid token id '{s}' in {path}"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        prompts.push((path.clone(), ids));
        framing.insert("token ids");
    }
    for path in text_files {
        texts.push((path.clone(), std::fs::read_to_string(path).map_err(|e| format!("read --prompt-file {path}: {e}"))?));
    }
    if !texts.is_empty() {
        let model = gaudium::model_text::ModelText::open(model_dir)?;
        let tok = model.tokenizer()?;
        let embeds = gaudium::engine::model_spec(model_dir)?.is_embedding;
        for (path, text) in texts {
            let rows = if embeds { model.embedding_ids(&tok, &text)? } else { vec![model.request_ids(&tok, &text)?] };
            for (ids, framed) in rows {
                prompts.push((path.clone(), ids));
                framing.insert(framed);
            }
        }
    }
    Ok((prompts, framing.into_iter().collect::<Vec<_>>().join(" + ")))
}

/// Host-only FP8 pre-pack: quantises a Gemma 4 or Qwen4-MoE checkpoint's matrices into `--fp8-cache <dir>`.
pub(super) fn run_fp8_pack(args: &[String], turn: &mut super::turn::Turn) -> Result<(), String> {
    let mut model_dir: Option<PathBuf> = env::var_os("GAUDIUM_MODEL").map(PathBuf::from);
    let mut cache: Option<PathBuf> = env::var_os("GAUDIUM_FP8_CACHE").map(PathBuf::from);
    let mut i = 0usize;
    while i < args.len() {
        let val = |i: usize| {
            args.get(i + 1)
                .cloned()
                .ok_or_else(|| format!("missing value for {}", args[i]))
        };
        if turn.reads(args, i) {
            return Ok(());
        }
        match args[i].as_str() {
            "--help" | "-h" => {}
            "--fp8-pack" => {}
            "--model" => {
                model_dir = Some(PathBuf::from(val(i)?));
                i += 1;
            }
            "--fp8-cache" => {
                cache = Some(PathBuf::from(val(i)?));
                i += 1;
            }
            other => return Err(format!("unknown --fp8-pack argument '{other}'")),
        }
        i += 1;
    }
    turn.begin()?;
    let model_dir =
        model_dir.ok_or_else(|| "missing --model <dir> (or GAUDIUM_MODEL env var)".to_string())?;
    let cache = cache
        .ok_or_else(|| "missing --fp8-cache <dir> (or GAUDIUM_FP8_CACHE env var)".to_string())?;
    let spec = gaudium::engine::model_spec(&model_dir)?;
    let st = match spec.family {
        gaudium::model_spec::ModelFamily::Qwen4Moe => {
            gaudium::engine::fp8_pack::prepack_qwen4_fp8_cache(&model_dir, &cache)?
        }
        _ => gaudium::engine::gemma4_fp8::prepack_fp8_cache(&model_dir, &cache)?,
    };
    println!(
        "FP8 PACK OK: {} matrices ({:.2} G codes), {} already cached, {:.1} s -> {}",
        st.matrices,
        st.codes as f64 / 1e9,
        st.from_cache,
        st.seconds,
        cache.display()
    );
    Ok(())
}

/// Live hardware end-to-end smoke test on Intel Gaudi 2 (HL-225).
pub(super) fn hpu_smoke() -> Result<(), String> {
    let api = Arc::new(SynapseApi::load_default().map_err(|e| e.to_string())?);
    let drv_ver = api.driver_version().map_err(|e| e.to_string())?;
    let mut dev = HpuDevice::open_gaudi2(Arc::clone(&api)).map_err(|e| e.to_string())?;
    let (free_b, total_b) = dev.memory_info().map_err(|e| e.to_string())?;

    let n = 128usize;
    let buf_bytes = (n * 2) as u64; // BF16
    let mut gb = GraphBuilder::new("gaudium_smoke_add_bf16");
    let ta = gb.add_persistent_tensor("a", SynDataType::Bf16, &[n as u64]);
    let tb = gb.add_persistent_tensor("b", SynDataType::Bf16, &[n as u64]);
    let tc = gb.add_persistent_tensor("out", SynDataType::Bf16, &[n as u64]);
    gb.add_node("add_fwd_bf16", "add0", &[ta, tb], &[tc], &[]);

    let cache = RecipeCache::from_env();
    let mut recipe = gb
        .compile(Arc::clone(&api), &cache, &drv_ver)
        .map_err(|e| e.to_string())?;

    let ws_plan = recipe.ws_size.max(4096);
    let planned_total = 3 * buf_bytes + ws_plan;
    dev.check_plan_fits(planned_total, 64 << 20)
        .map_err(|e| e.to_string())?;

    let addr_a = dev
        .dmalloc(buf_bytes, HbmCat::CatOther, "smoke_a")
        .map_err(|e| e.to_string())?;
    let addr_b = dev
        .dmalloc(buf_bytes, HbmCat::CatOther, "smoke_b")
        .map_err(|e| e.to_string())?;
    let addr_out = dev
        .dmalloc(buf_bytes, HbmCat::CatOther, "smoke_out")
        .map_err(|e| e.to_string())?;
    dev.seal_with_shared_workspace(ws_plan)
        .map_err(|e| e.to_string())?;

    // Verify AllocGuard actively blocks post-seal allocations
    if dev
        .dmalloc(128, HbmCat::CatOther, "illegal_post_seal")
        .is_ok()
    {
        return Err("AllocGuard failed to refuse post-seal dmalloc!".into());
    }

    recipe
        .bind_shared_workspace(&dev)
        .map_err(|e| e.to_string())?;

    let host_a: Vec<u16> = (0..n).map(|i| f32_to_bf16_rne(i as f32)).collect();
    let host_b: Vec<u16> = (0..n)
        .map(|i| f32_to_bf16_rne(10.0 + (i as f32) * 0.5))
        .collect();
    let bytes_a: Vec<u8> = host_a.iter().flat_map(|x| x.to_le_bytes()).collect();
    let bytes_b: Vec<u8> = host_b.iter().flat_map(|x| x.to_le_bytes()).collect();

    dev.copy_h2d_sync(&bytes_a, addr_a)
        .map_err(|e| e.to_string())?;
    dev.copy_h2d_sync(&bytes_b, addr_b)
        .map_err(|e| e.to_string())?;

    let mut bindings = BTreeMap::new();
    bindings.insert("a".to_owned(), addr_a);
    bindings.insert("b".to_owned(), addr_b);
    bindings.insert("out".to_owned(), addr_out);

    let ev0 = dev.create_event(true).map_err(|e| e.to_string())?;
    let ev1 = dev.create_event(true).map_err(|e| e.to_string())?;
    ev0.record_compute(&dev).map_err(|e| e.to_string())?;
    recipe
        .launch_checked(&dev, &bindings)
        .map_err(|e| e.to_string())?;
    ev1.record_compute(&dev).map_err(|e| e.to_string())?;
    ev1.synchronize().map_err(|e| e.to_string())?;
    let ns = gaudium::synapse::device::DeviceEvent::elapsed_ns(&ev0, &ev1).unwrap_or(0);

    let mut out_bytes = vec![0u8; bytes_a.len()];
    dev.copy_d2h_sync(addr_out, &mut out_bytes)
        .map_err(|e| e.to_string())?;

    for i in 0..n {
        let got_bits = u16::from_le_bytes([out_bytes[2 * i], out_bytes[2 * i + 1]]);
        let got = bf16_to_f32(got_bits);
        let expected = bf16_to_f32(f32_to_bf16_rne(
            bf16_to_f32(host_a[i]) + bf16_to_f32(host_b[i]),
        ));
        if got != expected {
            return Err(format!(
                "mismatch at lane {i}: got {got}, expected {expected}"
            ));
        }
    }

    println!(
        "GAUDI 2 HPU SMOKE PASS: driver={}, HBM={:.2}/{:.2} GiB free, recipe_ws={} B, cache_hit={}, device_time={:.1} us, 128/128 BF16 lanes bit-exact!",
        drv_ver,
        (free_b as f64) / (1u64 << 30) as f64,
        (total_b as f64) / (1u64 << 30) as f64,
        recipe.ws_size,
        recipe.from_cache,
        (ns as f64) / 1e3
    );
    Ok(())
}


/// `gaudium --trim-cache --cache-max-gb <N> [--cache-dir <dir>] [--cache-keep-days <D>] [--dry-run]`:
/// `Ok(false)` when a removal failed.
pub(super) fn run_trim_cache(args: &[String], turn: &mut super::turn::Turn) -> Result<bool, String> {
    let mut dir: Option<PathBuf> = None;
    let mut max_gb: Option<f64> = None;
    let mut keep_days = recipe_trim::DEFAULT_KEEP_DAYS;
    let mut dry_run = false;
    let mut i = 0usize;
    while i < args.len() {
        let next_val = |idx: &mut usize, name: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing value for {name}"))
        };
        if turn.reads(args, i) {
            return Ok(true);
        }
        match args[i].as_str() {
            "--help" | "-h" => {}
            "--trim-cache" => {}
            "--cache-dir" => dir = Some(PathBuf::from(next_val(&mut i, "--cache-dir")?)),
            "--cache-max-gb" => {
                max_gb = Some(parse_amount(&next_val(&mut i, "--cache-max-gb")?, "--cache-max-gb")?)
            }
            "--cache-keep-days" => {
                keep_days = parse_amount(&next_val(&mut i, "--cache-keep-days")?, "--cache-keep-days")?
            }
            "--dry-run" => dry_run = true,
            other => return Err(format!("unknown --trim-cache flag '{other}'")),
        }
        i += 1;
    }
    turn.begin()?;
    let dir = dir
        .or_else(|| RecipeCache::from_env().root().map(Path::to_path_buf))
        .ok_or("missing --cache-dir <dir> (or GAUDIUM_RECIPE_CACHE)")?;
    let max_gb = max_gb.ok_or("missing --cache-max-gb <N>")?;
    let opts = recipe_trim::TrimOptions::from_gib_days(max_gb, keep_days, dry_run)?;
    let rep = recipe_trim::trim(&dir, &opts).map_err(|e| format!("{}: {e}", dir.display()))?;
    for e in &rep.errors {
        eprintln!("{e}");
    }
    println!("{}", rep.summary(&dir, &opts));
    Ok(rep.errors.is_empty())
}

/// `gaudium --make-cert <dir> [--cert-names <list>] [--cert-days <N>] [--cert-overwrite]`.
pub(super) fn run_make_cert(args: &[String], turn: &mut super::turn::Turn) -> Result<(), String> {
    use gaudium::tls_cert::{
        detect_names, make_cert, parse_names, trust_steps, MakeCertOptions, CA_CERT, CA_DAYS,
        CA_KEY, DEFAULT_SERVER_DAYS, MAX_SERVER_DAYS, SERVER_CERT, SERVER_KEY,
    };
    let mut dir: Option<PathBuf> = None;
    let mut names = Vec::new();
    let mut names_given = false;
    let mut days = DEFAULT_SERVER_DAYS;
    let mut overwrite = false;
    let mut i = 0usize;
    while i < args.len() {
        let next_val = |idx: &mut usize, name: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing value for {name}"))
        };
        if turn.reads(args, i) {
            return Ok(());
        }
        match args[i].as_str() {
            "--help" | "-h" => {}
            "--make-cert" => {
                if dir.replace(PathBuf::from(next_val(&mut i, "--make-cert")?)).is_some() {
                    return Err("give --make-cert once".into());
                }
            }
            "--cert-names" => {
                names.extend(parse_names(&next_val(&mut i, "--cert-names")?)?);
                names_given = true;
            }
            "--cert-days" => {
                let v = next_val(&mut i, "--cert-days")?;
                days = match v.parse::<u64>() {
                    Ok(d) if (1..=MAX_SERVER_DAYS).contains(&d) => d,
                    _ => {
                        return Err(format!(
                            "--cert-days must be a whole number from 1 to {MAX_SERVER_DAYS} (got '{v}')"
                        ))
                    }
                };
            }
            "--cert-overwrite" => overwrite = true,
            other => return Err(format!("unknown --make-cert option '{other}'")),
        }
        i += 1;
    }
    turn.begin()?;
    let dir = dir.ok_or("--make-cert <dir>: the directory for the certificate files")?;
    let dir = std::path::absolute(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    if !names_given {
        names = detect_names();
        let shown: Vec<String> = names.iter().map(ToString::to_string).collect();
        println!(
            "No --cert-names given: using this machine's name and address ({}). Give --cert-names to name others.\n",
            if shown.is_empty() { "none found".into() } else { shown.join(", ") }
        );
    }
    let r = make_cert(&MakeCertOptions {
        dir: dir.clone(),
        names: names.clone(),
        days,
        overwrite,
        ca_days: CA_DAYS,
    })?;
    let shown: Vec<String> = r.names.iter().map(ToString::to_string).collect();
    if r.made_ca {
        println!("Made a new certificate authority and a server certificate in {}:", dir.display());
    } else {
        println!(
            "Made a new server certificate in {}, signed by the authority already there{}:",
            dir.display(),
            if r.replaced_server { " (the old server files are replaced)" } else { "" }
        );
    }
    println!(
        "  {CA_CERT}      the authority: trust it once on each device that opens the Web UI (below)\n\
         \x20 {CA_KEY}      its key (mode 0600): it stays on this machine, never copy it\n\
         \x20 {SERVER_CERT}  the server's certificate, then the authority's (for --tls-cert)\n\
         \x20 {SERVER_KEY}  the server's key (mode 0600, for --tls-key)\n\
         \n\
         Server certificate\n\
         \x20 names        {}\n\
         \x20 valid until  {} ({} days)\n\
         \x20 SHA-256      {}\n\
         Certificate authority (a device shows this fingerprint when the certificate is installed)\n\
         \x20 name         {}\n\
         \x20 valid until  {}\n\
         \x20 SHA-256      {}\n",
        shown.join(", "),
        r.server.not_after,
        r.server_days,
        r.server.sha256,
        r.ca.subject,
        r.ca.not_after,
        r.ca.sha256,
    );
    for n in names.iter().filter(|n| n.looks_public()) {
        println!(
            "Note: {n} looks like a public name or address. A server that is reached from the internet under it\n\
             is better served by a certificate from a public authority (or a TLS front end): this authority is\n\
             trusted only by the devices it is installed on.\n"
        );
    }
    let host = names.first().map(ToString::to_string).unwrap_or_else(|| "localhost".into());
    let host = if host.contains(':') { format!("[{host}]") } else { host };
    println!(
        "Start the server with\n\
         \x20 gaudium --serve ... --tls-cert {} --tls-key {}\n\
         and open https://{host}:<port>/ (plain HTTP on the same port is sent there; see --tls-http).\n\
         \n\
         Trust the authority once on each device; every server certificate it signs is then trusted:\n\
         {}\n\
         \n\
         A new name or address, or the renewal before the date above: run the same command with\n\
         --cert-overwrite. The authority stays, so the devices need nothing new.",
        r.server.path.display(),
        r.server_key.display(),
        trust_steps(&r.ca.path),
    );
    Ok(())
}


pub(super) fn run_embed(args: &[String], turn: &mut super::turn::Turn) -> Result<(), String> {
    let mut model_dir: Option<PathBuf> = env::var("GAUDIUM_MODEL")
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let mut kernels_dir: Option<PathBuf> = env::var("GAUDIUM_KERNELS")
        .ok()
        .filter(|s| !s.is_empty())
        .map(PathBuf::from);
    let mut max_ctx = KV_CHUNK;
    let mut embed_batch = gaudium::engine::embed::DEFAULT_EMBED_BATCH;
    let mut pooling: Option<gaudium::model_spec::PoolingType> = None;
    let mut cache_dir: Option<PathBuf> = None;
    let mut no_cache = false;
    let mut build_cache = false;
    let mut mock_engine = false;
    let mut verbose = false;
    let mut texts: Vec<String> = Vec::new();
    let mut q3_h6: Option<PathBuf> = None;
    let mut precision = WeightPrecision::Auto;
    let (mut fp8_act, mut fp8_cache) = (None, None);
    let mut embed_flags = Vec::new();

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
        embed_flags.push(flag);
        match flag {
            "--help" | "-h" => {}
            "--embed" => {
                if let Some(next) = args.get(i + 1) {
                    if !next.starts_with('-') {
                        texts.push(next.clone());
                        i += 1;
                    }
                }
            }
            "--prompt" => texts.push(next_val(&mut i, "--prompt")?),
            "--model" => model_dir = Some(PathBuf::from(next_val(&mut i, "--model")?)),
            "--kernels" => kernels_dir = Some(PathBuf::from(next_val(&mut i, "--kernels")?)),
            "--max-ctx" => {
                let s = next_val(&mut i, "--max-ctx")?;
                max_ctx = s
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| format!("invalid --max-ctx '{s}'"))?;
            }
            "--embed-batch" => {
                let s = next_val(&mut i, "--embed-batch")?;
                let raw = s
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| format!("invalid --embed-batch '{s}'"))?;
                embed_batch = gaudium::engine::embed::normalize_embed_batch(raw)?;
            }
            "--pooling" => {
                let s = next_val(&mut i, "--pooling")?;
                pooling = Some(gaudium::model_spec::PoolingType::parse(&s).ok_or_else(|| {
                    format!("invalid --pooling '{s}' (last, mean, cls)")
                })?);
            }
            "--q3-direct" => {
                if q3_h6.replace(PathBuf::from(next_val(&mut i, "--q3-direct")?)).is_some() {
                    return Err("duplicate --q3-direct".into());
                }
            }
            "--precision" => {
                let s = next_val(&mut i, "--precision")?;
                precision = WeightPrecision::parse(&s).ok_or_else(|| format!("invalid --precision '{s}' (auto, bf16, fp8)"))?;
            }
            "--fp8-act" => fp8_act = Some(PathBuf::from(next_val(&mut i, "--fp8-act")?)),
            "--fp8-cache" => fp8_cache = Some(PathBuf::from(next_val(&mut i, "--fp8-cache")?)),
            "--cache-dir" => cache_dir = Some(PathBuf::from(next_val(&mut i, "--cache-dir")?)),
            "--no-cache" => no_cache = true,
            "--build-cache" => build_cache = true,
            "--mock-engine" => mock_engine = true,
            "--verbose" | "-v" => verbose = true,
            other => return Err(format!("unknown --embed flag '{other}'")),
        }
        i += 1;
    }
    turn.begin_with_flags(&embed_flags)?;

    let model_dir =
        model_dir.ok_or_else(|| "missing --model <dir> (or GAUDIUM_MODEL env var)".to_string())?;
    let kernels_dir = match kernels_dir {
        Some(d) => d,
        None if mock_engine => PathBuf::new(),
        None => return Err("missing --kernels <dir> (or GAUDIUM_KERNELS env var)".into()),
    };

    let text = gaudium::model_text::ModelText::open(&model_dir)?;
    let spec = text.spec()?;
    let tok = text.tokenizer_for(&spec)?;
    let mut cfg = Qwen3Config::new(model_dir.clone(), kernels_dir);
    cfg.max_ctx = max_ctx;
    cfg.cache_dir = cache_dir;
    cfg.no_cache = no_cache;
    cfg.verbose = verbose;
    cfg.embed_mode = true;
    cfg.embed_batch = embed_batch;
    cfg.embed_pooling = pooling;

    if q3_h6.is_some() && (build_cache || mock_engine) {
        return Err("--q3-direct has no recipes to build and no mock engine".into());
    }
    if q3_h6.is_some() {
        gaudium::engine::option_support::check_direct_load(
            &cfg,
            gaudium::engine::option_support::DirectEngine::Qwen3Embed,
        )?;
    }
    if q3_h6.is_none() && (precision.converts() || fp8_act.is_some() || fp8_cache.is_some()) {
        return Err("FP8 weights of an embedding model need --q3-direct".into());
    }
    if precision == WeightPrecision::Lbf16 {
        return Err("--precision lbf16 is currently only wired for Direct Muse Glimmer (not embeddings)".into());
    }
    (cfg.precision, cfg.fp8_act, cfg.fp8_cache) = (precision, fp8_act, fp8_cache);
    if build_cache {
        return gaudium::engine::build_cache(&cfg, &[]);
    }
    if texts.is_empty() {
        return Err("provide at least one --embed <text> input (or --build-cache)".into());
    }

    let items: Vec<Vec<i32>> = texts
        .iter()
        .map(|t| text.encode_embedding_text(&tok, t))
        .collect();
    if verbose {
        eprintln!(
            "[gaudium] embed standalone inputs={} tokens={:?} pooling={:?}",
            items.len(),
            items.iter().map(Vec::len).collect::<Vec<_>>(),
            pooling.unwrap_or(spec.pooling),
        );
    }

    gaudium::signals::install();
    let mut engine: Box<dyn GenEngine> = if mock_engine {
        Box::new(gaudium::engine::mock::MockEngine::load(&cfg, 60.0)?)
    } else if let Some(h6) = q3_h6.as_deref() {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        { gaudium::engine::qwen3::direct::load(&cfg, h6, None, false)? }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        { let _ = h6; return Err("--q3-direct requires Linux x86-64".into()); }
    } else {
        load_engine(&cfg)?
    };
    let report = engine.embed_batch(
        &items,
        &gaudium::engine::EmbedOpts {
            pooling,
            dimensions: None,
            normalize: true,
        },
        None,
    )?;
    let model_id = model_dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("embedding")
        .to_string();
    let json = gaudium::engine::embed::format_embeddings_json(
        &model_id,
        &report.embeddings,
        report.prompt_tokens,
        false,
    );
    println!("{json}");
    Ok(())
}


pub(super) fn run_core_self_check() {
    // Smoke-check Slice 1 + Slice 2 verified core
    let mut dev = DeviceGuard::new();
    dev.transition(DevEvent::EvSynInit).expect("syn init");
    dev.transition(DevEvent::EvDevAcquire).expect("acquire");
    dev.transition(DevEvent::EvStreamsCreate).expect("streams");
    dev.transition(DevEvent::EvSealAlloc).expect("seal");

    let mut rec = RecipeGuard::new();
    rec.compile();
    rec.bind_workspace(256 << 20, 512 << 20, true)
        .expect("workspace fits");

    let mut slot = ExpertSlotGuard::new();
    slot.begin_fill().expect("fill");
    slot.mark_loaded().expect("loaded");
    slot.publish().expect("publish");

    let mut req = RequestGuard::new();
    req.apply(ReqEvent::EvReqStartPrefill).expect("prefill");
    req.apply(ReqEvent::EvReqPrefillDone).expect("decode");
    req.apply(ReqEvent::EvReqFinishStop).expect("stop");

    let mut pool = BlockPoolTracker::new(BLOCKS_PER_SLAB);
    pool.alloc(7).expect("alloc 7 blocks");

    let gib = 1u64 << 30;
    let usable = usable_hbm_bytes(96 * gib, 4 * gib, gib);
    let mut ledger = HbmLedgerGuard::new();
    ledger.record(HbmCat::CatWeights, 54 * gib);
    ledger.record(HbmCat::CatKv, 24 * gib);
    let margin = check_hbm_fit(ledger.total_bytes(), usable).expect("HBM fits");

    let budget = SequenceBudget::admit(1024, Some(4096), 262_144).expect("prompt admitted");
    validate_gqa(24, 4, 256).expect("Qwen3.8-27B GQA");
    validate_gdn(16, 48, 4).expect("Qwen3.8-27B GDN");
    validate_hidden(5120, 248_320).expect("Qwen3.8-27B hidden/vocab");

    println!(
        "Gaudium RustyBends v1 core OK:\n  \
         Slice 1: dev={:?}, recipe={:?}, slot={:?}, req={:?}\n  \
         Slice 2: pool={}/{}x{}MiB, hbm_margin={}GiB, served_ctx={}, seq_rem={}",
        dev.state(),
        rec.state(),
        slot.state(),
        req.state(),
        pool.allocated(),
        pool.capacity(),
        BLOCK_BYTES >> 20,
        margin >> 30,
        advertised_served_ctx(262_144),
        budget.remaining()
    );
}

fn report_fp8_calibration_progress(name: &str, prompt_tokens: usize, ttft_ms: f64) {
    gaudium::engine::direct_left::tell(format_args!(
        "[calibrate] {name}: {prompt_tokens} prompt tokens, prefill {ttft_ms:.1} ms"
    ));
}

#[cfg(test)]
mod tests {
    #[cfg(unix)]
    #[test]
    fn fp8_calibration_progress_survives_broken_stderr() {
        use super::{env, report_fp8_calibration_progress};
        use std::io::{self, Write};
        use std::os::{fd::OwnedFd, unix::net::UnixStream};
        use std::process::{Command, Stdio};

        const CHILD: &str = "GAUDIUM_CALIBRATION_PROGRESS_TEST";
        match env::var(CHILD).as_deref() {
            Ok("broken") => {
                let error = io::stderr().write_all(b"check stderr").unwrap_err();
                assert_eq!(error.kind(), io::ErrorKind::BrokenPipe);
            }
            Ok("open") => {}
            _ => {
                let mut child = Command::new(env::current_exe().unwrap());
                child.args(["--exact", std::thread::current().name().unwrap(), "--nocapture"]);
                let normal = child.env(CHILD, "open").output().unwrap();
                assert!(normal.status.success(), "{normal:?}");
                assert_eq!(normal.stderr, b"[calibrate] prose: 17 prompt tokens, prefill 2.5 ms\n");

                let (writer, reader) = UnixStream::pair().unwrap();
                drop(reader);
                let broken = child.env(CHILD, "broken")
                    .stderr(Stdio::from(OwnedFd::from(writer)))
                    .output().unwrap();
                assert!(broken.status.success() && String::from_utf8_lossy(&broken.stdout).contains("1 passed"), "{broken:?}");
                return;
            }
        }
        report_fp8_calibration_progress("prose", 17, 2.5);
    }
}

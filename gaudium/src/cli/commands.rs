//! Standalone CLI utility commands (inspect, compare, tokenize, calibrate, pack, smoke, embed, self-check).

use std::collections::BTreeMap;
use std::env;
use std::io::Write;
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
use gaudium::engine::qwen3::{Qwen3Config, KV_CHUNK};
use gaudium::engine::{direct_target::DirectTarget, option_support::DirectEngine, GenEngine};
use gaudium::fp8::{bf16_to_f32, f32_to_bf16_rne, load_act_sites, store_act_scales};
use gaudium::model_spec::ModelSpec;
use gaudium::safetensors::SafetensorsStore;
use gaudium::synapse::device::HpuDevice;
use gaudium::synapse::ffi::{SynDataType, SynapseApi};
use gaudium::synapse::graph::GraphBuilder;
use gaudium::synapse::recipe_cache::RecipeCache;
use gaudium::verified::{DevEvent, HbmCat, ReqEvent};

/// `gaudium --vision-suite <suite.json> [options] [-- <generate options>]`.
pub(super) fn run_vision_suite(args: &[String], turn: &mut super::turn::Turn) -> Result<bool, String> {
    use gaudium::vision::suite::{run, SuiteOptions};
    let mut o = SuiteOptions::default();
    let mut suite = None;
    let mut out: Option<PathBuf> = None;
    let mut retired: Option<&'static str> = None;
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
            "--h6" => {
                let path = next(&mut i, "--h6")?;
                if path.is_empty() {
                    return Err("--h6 requires an H6 file".into());
                }
                if o.h6.replace(PathBuf::from(path)).is_some() {
                    return Err("duplicate --h6".into());
                }
            }
            "--cache-dir" => o.cache_dir = Some(PathBuf::from(next(&mut i, "--cache-dir")?)),
            "--out" => out = Some(PathBuf::from(next(&mut i, "--out")?)),
            "--only" => o.only.push(next(&mut i, "--only")?),
            "--build-cache" => {
                retired.get_or_insert(super::direct::RETIRED_BUILD_CACHE);
            }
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
    let handed_on = super::turn::Turn::forwarded_flags(|turn| super::generate::run_generate(&o.extra, turn));
    let extra_flags = match handed_on.map_err(|e| format!("after --: {e}"))? {
        super::turn::Forwarded::Help => return Ok(true),
        super::turn::Forwarded::Flags(flags) => flags,
    };
    if let Some(msg) = retired {
        return Err(msg.into());
    }
    if let Some(h6) = &o.h6 {
        if gaudium::engine::direct_target::FAMILIES
            .iter()
            .any(|t| extra_flags.iter().any(|f| f == t.flag))
        {
            return Err("after --: select only one Direct backend and H6 file for this checkpoint".into());
        }
        let mut combined = vec!["--h6".to_string(), h6.display().to_string()];
        combined.extend(o.extra.iter().cloned());
        super::generate::parse_forwarded_flags(&combined)
            .map_err(|e| format!("after --: {e}"))?;
    }
    if extra_flags.iter().any(|f| f == "--model") {
        return Err("after --: duplicate --model: vision-suite sets --model per row".into());
    }
    if o.kernels.is_some() && extra_flags.iter().any(|f| f == "--kernels") {
        return Err("after --: duplicate --kernels: given both to --vision-suite and after --".into());
    }
    o.suite = suite
        .filter(|path| !path.as_os_str().is_empty())
        .ok_or_else(|| "--vision-suite <suite.json>".to_string())?;
    o.parse_generate_flags = Some(super::generate::parse_forwarded_flags);
    o.validate_child_command = Some(super::generate::validate_complete_generate_flags);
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
    run_fp8_calibrate_with(
        args,
        turn,
        (&mut std::io::stdout(), &mut std::io::stderr()),
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        |cfg, selected| {
            let h6 = selected.h6.as_path();
            Ok(match selected.target.engine {
                DirectEngine::MuseGlimmer => Box::new(gaudium::engine::muse_glimmer::direct::load(cfg, h6, None)?),
                DirectEngine::Gemma4 => gaudium::engine::gemma4::direct::calibrate(cfg, h6)?,
                DirectEngine::Qwen4 => {
                    use gaudium::engine::qwen4::direct::{load_with_options, Options};
                    Box::new(load_with_options(cfg, h6, None, Options::TOKEN)?)
                }
                DirectEngine::Qwen3 => Box::new(gaudium::engine::qwen3::direct::load(cfg, h6, None, false)?),
                _ => return Err("Direct FP8 calibration supports Qwen3, Qwen4, Gemma 4 and Muse Glimmer".into()),
            })
        },
    )
}

pub(super) fn run_fp8_calibrate_with(
    args: &[String],
    turn: &mut super::turn::Turn,
    (stdout, stderr): (&mut impl Write, &mut impl Write),
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    load_direct: impl FnOnce(&Qwen3Config, &super::direct::Selection) -> Result<Box<dyn MeasuresScales>, String>,
) -> Result<(), String> {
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
    let mut direct = super::direct::DirectArgs::default();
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
        if direct.parse(flag, false, || next_val(&mut i, flag))? {
            i += 1;
            continue;
        }
        match flag {
            "--help" | "-h" => {}
            "--fp8-calibrate" => {}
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
    direct.check_single()?;
    if check.is_some() && out.is_some() {
        return Err("--check measures a table and writes none: leave --out away".into());
    }
    let model_dir =
        model_dir.ok_or_else(|| "missing --model <dir> (or GAUDIUM_MODEL env var)".to_string())?;
    let text = gaudium::model_text::ModelText::open(&model_dir)?;
    let detected = DirectTarget::checkpoint(&text);
    let selected = direct.single(|| detected.clone())?;
    if !selected.target.measures_scales() {
        return Err(format!("{} has no FP8 activation scale collector", selected.target.engine.label()));
    }
    if let Ok(actual) = &detected {
        selected.check(*actual)?;
    }
    // Direct Muse Glimmer has a place of its own to look when no directory is named.
    let kernels_dir = match (kernels_dir, selected.target.engine) {
        (Some(d), _) => d,
        (None, DirectEngine::MuseGlimmer) => PathBuf::new(),
        (None, _) => {
            return Err("missing --kernels <dir> (or GAUDIUM_KERNELS env var)".to_string())
        }
    };
    let out = out.unwrap_or_else(|| default_fp8_dir(&model_dir).join(ACT_TABLE_FILE));
    let q3_direct = selected.target.engine == DirectEngine::Qwen3;
    let source = (q3_direct && check.is_none())
        .then(|| gaudium::engine::fp8_pack::Q3Source::of(&model_dir))
        .transpose().map_err(|e| format!("identify calibration checkpoint: {e}"))?;
    // the table the new measurement is held against: read before any card time
    let read = |path: &Path| {
        if q3_direct {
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

    detected?;
    // The selector, the checkpoint and the table agree: only now the global options take effect.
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
    gaudium::engine::option_support::check_direct_load(&cfg, selected.target.engine)?;

    gaudium::signals::install();
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let engine = load_direct(&cfg, &selected)?;
    #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
    let engine: Box<dyn MeasuresScales> = return Err("Direct requires Linux x86-64".into());
    let (measured, table, rows, fit) = super::generate::run_and_close(engine, |engine| engine.teardown_status(), |engine| {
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
        let mut fit = String::new();
        if let Some((path, (known, in_bf16))) = &known {
            let (mut clips, missing) = measured.against(known);
            // a site that stays in BF16 has no scale to clip at
            clips.retain(|c| !in_bf16.contains(&c.site));
            let lost = clips.iter().filter(|c| c.any()).count();
            for c in clips.iter().filter(|c| verbose || c.any()) {
                fit += &format!("[calibrate] {}: {} of {} values clip at k={} (largest {}, table {})\n", c.site, c.clipped, c.values, c.scale.k, c.amax, c.scale.amax);
            }
            fit += &format!("[calibrate] {}: {lost} of {} sites clip on these texts, {} measured sites have no scale\n", path.display(), clips.len(), missing.len());
            if check.is_some() && (lost > 0 || !missing.is_empty()) {
                // (the misfit is the result, whether or not its lines could be written)
                let _ = tell(stdout, &fit);
                return Err("the table does not fit these texts: calibrate again with texts like them".into());
            }
        }
        Ok((measured, table, rows, fit))
    })?;
    // TODO(rusty-bends-overhaul): write a table or report success only after a clean Direct close.
    tell(stdout, &fit).map_err(|e| format!("write the calibration report: {e}"))?;
    if check.is_some() {
        return Ok(());
    }
    let kept = measured.kept();
    let mut sites = String::new();
    for (site, a) in table.iter().filter(|_| verbose) {
        sites += &format!("[calibrate] {site} k={} amax={} rms={} lost={:.4}\n", a.k, a.amax, a.rms, measured.lost(site));
    }
    let mut report = String::new();
    for site in &kept {
        report += &format!("[calibrate] {site}: the scale for its largest value ({}) turns {:.0} % of the others into zero: the layer's feed-forward block stays in BF16\n", table[site].amax, 100.0 * measured.lost(site));
    }
    let (kmin, kmax) = table.values().fold((i32::MAX, i32::MIN), |(lo, hi), a| {
        (lo.min(a.k), hi.max(a.k))
    });
    report += &format!(
        "FP8 CALIBRATION OK: {} sites from {} prompts ({rows} rows), k in [{kmin}, {kmax}] -> {}\n",
        table.len(),
        prompts.len(),
        out.display()
    );
    if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    }
    match source {
        Some(source) => source.store(&cfg.model_dir, &out, &table, &kept, &framing),
        None => store_act_scales(&out, &table, &kept, &framing),
    }.map_err(|e| format!("write {}: {e}", out.display()))?;
    // TODO(rusty-bends-overhaul): no step behind the written table makes the run fail.
    let _ = tell(stderr, &sites);
    if let Err(e) = tell(stdout, &report) {
        let _ = tell(stderr, &format!("[calibrate] {} is written, but not all of its report: {e}\n", out.display()));
    }
    Ok(())
}

/// Writes `text` through to the end of `out`, past its buffer.
fn tell(out: &mut impl Write, text: &str) -> std::io::Result<()> {
    out.write_all(text.as_bytes())?;
    out.flush()
}

/// Keep the command discoverable until Direct can produce and reload these tables. Its options
/// are still read, so a request for help is told from a value, and nothing is set up.
pub(super) fn run_kv_calibrate(args: &[String], turn: &mut super::turn::Turn) -> Result<(), String> {
    let mut i = 0usize;
    while i < args.len() {
        if turn.reads(args, i) {
            return Ok(());
        }
        match args[i].as_str() {
            "--help" | "-h" | "--kv-calibrate" | "--no-cache" | "--verbose" | "-v" => {}
            flag @ ("--model" | "--kernels" | "--prompt-ids-file" | "--prompt-file" | "--out" | "--max-ctx"
            | "--precision" | "--fp8-act" | "--fp8-cache" | "--cache-dir") => {
                i += 1;
                if i == args.len() {
                    return Err(format!("missing value for {flag}"));
                }
            }
            other => return Err(format!("unknown --kv-calibrate argument '{other}'")),
        }
        i += 1;
    }
    turn.command()?;
    Err("Direct K/V scale calibration and reload are pending (#785). No scale table was written".into())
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


/// Retired Synapse recipe-cache trim command.
/// Parses its legacy flags so `--help` works and `--trim-cache` is only matched as a real flag,
/// then refuses without running global front-option setup.
pub(super) fn run_trim_cache(args: &[String], turn: &mut super::turn::Turn) -> Result<bool, String> {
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
            "--help" | "-h" | "--trim-cache" | "--dry-run" => {}
            flag @ ("--cache-dir" | "--cache-max-gb" | "--cache-keep-days") => {
                let _ = next_val(&mut i, flag)?;
            }
            other => return Err(format!("unknown --trim-cache flag '{other}'")),
        }
        i += 1;
    }
    turn.command()?;
    Err(super::direct::RETIRED_TRIM_CACHE.into())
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
    let mut stdout = std::io::stdout();
    run_embed_with(
        args,
        turn,
        &mut stdout,
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        |cfg, h6| gaudium::engine::qwen3::direct::load(cfg, h6, None, false),
    )
}

pub(super) fn run_embed_with(
    args: &[String],
    turn: &mut super::turn::Turn,
    out: &mut impl Write,
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    load_direct: impl FnOnce(&Qwen3Config, &Path) -> Result<Box<dyn GenEngine>, String>,
) -> Result<(), String> {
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
    let mut mock_engine = false;
    let mut verbose = false;
    let mut texts: Vec<String> = Vec::new();
    let mut direct = super::direct::DirectArgs::default();
    let mut precision = WeightPrecision::Auto;
    let (mut fp8_act, mut fp8_cache) = (None, None);
    let mut retired: Option<&'static str> = None;

    let mut options = super::arguments::Arguments::new(args, turn.explicit_task());
    while let Some((flag, i)) = options.next() {
        if turn.reads(args, i) {
            return Ok(());
        }
        if direct.read(&mut options, flag, false)? {
            continue;
        }
        match flag {
            "--help" | "-h" => {}
            "--embed" => {
                options.repeatable();
                if let Some(text) = options.optional_text() {
                    texts.push(text);
                }
            }
            "--prompt" => {
                options.repeatable();
                texts.push(options.text()?);
            }
            "--model" => model_dir = Some(options.path()?),
            "--kernels" => kernels_dir = Some(options.path()?),
            "--max-ctx" => {
                let s = options.value()?;
                max_ctx = s
                    .parse::<u64>()
                    .ok()
                    .filter(|&n| n > 0)
                    .ok_or_else(|| format!("invalid --max-ctx '{s}'"))?;
            }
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
                pooling = Some(gaudium::model_spec::PoolingType::parse(&s).ok_or_else(|| {
                    format!("invalid --pooling '{s}' (last, mean, cls)")
                })?);
            }
            "--precision" => {
                let s = options.value()?;
                precision = WeightPrecision::parse(&s).ok_or_else(|| format!("invalid --precision '{s}' (auto, bf16, fp8)"))?;
            }
            "--fp8-act" => fp8_act = Some(options.path()?),
            "--fp8-cache" => fp8_cache = Some(options.path()?),
            "--cache-dir" => cache_dir = Some(options.path()?),
            "--no-cache" => no_cache = true,
            "--build-cache" => {
                options.repeatable();
                retired.get_or_insert(super::direct::RETIRED_BUILD_CACHE);
            }
            "--mock-engine" => mock_engine = true,
            "--verbose" | "-v" => verbose = true,
            other => return Err(format!("unknown --embed flag '{other}'")),
        }
        options.finish_option()?;
    }
    turn.command()?;
    if let Some(msg) = retired {
        return Err(msg.into());
    }
    direct.check_single()?;
    if direct.configured() && mock_engine {
        return Err("Direct embeddings have no mock engine".into());
    }
    if mock_engine && (precision.converts() || fp8_act.is_some() || fp8_cache.is_some()) {
        return Err("FP8 embedding weights require a Direct load".into());
    }
    if precision == WeightPrecision::Lbf16 {
        return Err("--precision lbf16 is currently only wired for Direct Muse Glimmer (not embeddings)".into());
    }
    let (task, live) = (turn.explicit_task(), !mock_engine);
    if !task {
        turn.begin_as(live)?;
    }

    if texts.is_empty() {
        return Err("provide at least one --prompt <text> or --embed <text> input".into());
    }
    let model_dir =
        model_dir.ok_or_else(|| "missing --model <dir> (or GAUDIUM_MODEL env var)".to_string())?;
    let kernels_dir = match kernels_dir {
        Some(d) => d,
        None if mock_engine => PathBuf::new(),
        None => return Err("missing --kernels <dir> (or GAUDIUM_KERNELS env var)".into()),
    };

    let text = gaudium::model_text::ModelText::open(&model_dir)?;
    let spec = text.spec()?;
    let selected = if mock_engine {
        None
    } else {
        let target = DirectTarget::from_spec(&text, &spec)?;
        let selected = direct.single(|| Ok(target))?;
        selected.check(target)?;
        if spec.family != gaudium::model_spec::ModelFamily::Qwen3 {
            return Err("Direct embeddings require a dense Qwen3 checkpoint".into());
        }
        Some(selected)
    };
    if task {
        turn.begin_as(live)?;
    }
    let tok = text.tokenizer_for(&spec)?;
    let mut cfg = Qwen3Config::new(model_dir.clone(), kernels_dir);
    cfg.max_ctx = max_ctx;
    cfg.cache_dir = cache_dir;
    cfg.no_cache = no_cache;
    cfg.verbose = verbose;
    cfg.embed_mode = true;
    cfg.embed_batch = embed_batch;
    cfg.embed_pooling = pooling;
    (cfg.precision, cfg.fp8_act, cfg.fp8_cache) = (precision, fp8_act, fp8_cache);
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
    let engine: Box<dyn GenEngine> = if mock_engine {
        Box::new(gaudium::engine::mock::MockEngine::load(&cfg, 60.0)?)
    } else {
        let selected = selected.ok_or("missing Direct embedding target")?;
        let engine = selected.target.load_kind(true, false)?;
        gaudium::engine::option_support::check_direct_load(&cfg, engine)?;
        gaudium::engine::check_standalone_placement(&cfg, engine)?;
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        { load_direct(&cfg, &selected.h6)? }
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        { return Err("Direct requires Linux x86-64".into()); }
    };
    let report = super::generate::run_loaded_generation(engine, |engine| {
        engine.embed_batch(
            &items,
            &gaudium::engine::EmbedOpts {
                pooling,
                dimensions: None,
                normalize: true,
            },
            None,
        )
    })?;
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
    // TODO(rusty-bends-overhaul): print embedding JSON only after engine drop and clean teardown.
    writeln!(out, "{json}").map_err(|e| format!("write embeddings: {e}"))?;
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

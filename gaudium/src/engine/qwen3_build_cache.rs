//! Recipe pre-compilation without the card (a child module of `engine::qwen3`).
//!
//! Compiling a graph needs the SynapseAI graph compiler and the kernel glue, not the device: only
//! `synInitialize` is called here, never a device acquire, so this runs beside a process that owns
//! the card. It walks the compile phase of `Qwen3Engine::load` with the same builders, kernel
//! fingerprints and runtime `prepare` functions, so every recipe it writes is the recipe a load
//! with the same options looks up. Recipes with the vendor expert-select node take tens of
//! seconds each to compile on the host (measured with the routed MoE form), and a large context
//! has one decode-step recipe per KV chunk count: compiled here, they cost no card time.
//!
//! Scope of this pass: the mixture-of-experts family (the other families compile in seconds).

use super::*;

/// Compiles into the recipe cache every recipe `Qwen3Engine::load(cfg)` compiles, the full-tile
/// prefill recipes and the drafter's own recipes of every KV chunk count, and the speculative
/// step recipes of the chunk counts in `spec_chunks` (a load compiles only the first and the last
/// chunk count of a large context; the others on first use inside a request).
pub fn build_cache(cfg: &Qwen3Config, spec_chunks: &[u64]) -> Result<(), String> {
    let t_start = Instant::now();
    if cfg.no_cache {
        return Err("--build-cache writes the recipe cache: drop --no-cache".into());
    }
    let mut spec = crate::engine::model_spec(&cfg.model_dir)?;
    spec.validate()
        .map_err(|e| format!("verified ModelSpec validation failed: {e}"))?;
    crate::engine::fp8_pack::resolve_precision(cfg, &mut spec)?;
    if !(spec.family == ModelFamily::Qwen35Moe && crate::engine::moe::supported_shape(&spec)) {
        return Err(format!(
            "--build-cache covers the Qwen3.5 mixture-of-experts family in this build (got {:?})",
            spec.family
        ));
    }
    let n_lanes = served_lanes(cfg, &spec) as usize;
    let mut required_elfs = crate::engine::moe::QWEN35_MOE_ELFS.to_vec();
    // [moe] the slot cache's graphs (`--moe-cache-mb`) or mixed-precision AutoRound plan, as a
    // load of this configuration makes them
    moe_cache_plan(cfg, &spec, n_lanes)?.apply(&mut spec, &mut required_elfs);
    if let Some(ar) = moe_autoround_plan(cfg, &spec, n_lanes)? {
        for elf in ar.required_elfs() {
            if !required_elfs.contains(&elf) {
                required_elfs.push(elf);
            }
        }
        eprintln!("[gaudium] {}", ar.describe(&spec));
        spec.autoround_plan = Some(ar);
    }
    let has_gdn = spec.n_linear_layers() > 0;
    let max_ctx = align_up(cfg.max_ctx.max(KV_CHUNK), KV_CHUNK);
    let max_chunks = max_ctx / KV_CHUNK;
    let prefill_tile = cfg.prefill_tile.clamp(1, MAX_PREFILL_TILE);

    let kenv = KernelEnv::configure_from_dir(&cfg.kernels_dir)?;
    let elf_hashes = kenv.fingerprint_hashes(&required_elfs)?;
    let api = Arc::new(SynapseApi::load_default().map_err(|e| format!("load libSynapse.so: {e}"))?);
    let driver_version = api.driver_version().unwrap_or_else(|_| "unknown".into());
    // SAFETY: the first Synapse lifecycle call of this process; no device is acquired.
    let st = unsafe { (api.syn_initialize)() };
    if st != 0 {
        return Err(format!("synInitialize failed with status {st}"));
    }
    let cache = match &cfg.cache_dir {
        Some(dir) => RecipeCache::at_dir(dir),
        None => RecipeCache::from_env(),
    }.for_offcard_build(true);
    eprintln!(
        "[gaudium] build-cache: no device opened; driver={driver_version} family={:?} max_ctx={max_ctx} ({max_chunks} chunks) lanes={n_lanes}",
        spec.family
    );
    if (n_lanes as u64) < cfg.lanes {
        eprintln!(
            "[gaudium] lanes: {n_lanes} of the {} asked for (this engine, drafter or load has no batched steps for more)",
            cfg.lanes
        );
    }

    let mut n = [0usize; 2]; // [compiled, already cached]
    let res = (|| -> Result<(), String> {
        let mut one = |gb: GraphBuilder| -> Result<CompiledRecipe, String> {
            let t0 = Instant::now();
            let r = gb
                .compile(Arc::clone(&api), &cache, &driver_version)
                .map_err(|e| format!("compile {}: {e}", r_name(&gb)))?;
            n[usize::from(r.from_cache)] += 1;
            if cfg.verbose || !r.from_cache {
                eprintln!(
                    "[gaudium] recipe {} cache_hit={} ws={:.2} MiB ({:.2}s)",
                    r.name,
                    r.from_cache,
                    r.ws_size as f64 / (1024.0 * 1024.0),
                    t0.elapsed().as_secs_f64()
                );
            }
            Ok(r)
        };
        // the compile phase of `Qwen3Engine::load`, in its order
        one(build_head_t1_graph(&spec))?;
        let chunk_counts = crate::core::chunks::recipe_chunk_counts(max_chunks);
        for &nch in &chunk_counts {
            one(build_decode_step_graph(&spec, max_ctx, nch, &elf_hashes))?;
        }
        if prefill_tile > 1 {
            one(build_prefill_attn_layer_graph(
                &spec,
                prefill_tile,
                max_ctx,
                1,
                &elf_hashes,
            ))?;
            if has_gdn {
                one(build_prefill_linear_layer_graph(
                    &spec,
                    prefill_tile,
                    &elf_hashes,
                ))?;
            }
            one(build_embed_graph(&spec, prefill_tile))?;
        }
        // the attention prefill recipe of every later chunk count (first use is inside a request)
        if prefill_tile > 1 {
            for &nch in &chunk_counts[1..] {
                one(build_prefill_attn_layer_graph(
                    &spec,
                    prefill_tile,
                    max_ctx,
                    nch,
                    &elf_hashes,
                ))?;
            }
        }
        moe_rt::RoutedPrefill::prepare(&spec, prefill_tile, &elf_hashes, &api, &cache, &driver_version, true)?;
        {
            // a prompt's last tile runs a ladder width (`q3_tile_at`; the MoE family keeps the
            // plain DeltaNet form, whose kernels stop at the tile's valid rows): every width's
            // embed, layer and routed-expert recipes, the attention layer at each chunk count
            let pads = q3_tile_pads(cfg.fp8_calibrate || cfg.kv_calibrate, has_gdn, false);
            let keys = q3_tile_keys(max_ctx, prefill_tile, max_chunks, pads);
            let mut later = 0usize;
            if prefill_tile > 1 && pads {
                let widths: std::collections::BTreeSet<u64> = keys.iter().map(|k| k.0).collect();
                for &t in widths.iter().filter(|&&t| t < prefill_tile) {
                    one(build_embed_graph(&spec, t))?;
                    if has_gdn {
                        one(build_prefill_linear_layer_graph(&spec, t, &elf_hashes))?;
                    }
                }
                for &(t, nch) in keys.iter().filter(|k| k.0 < prefill_tile) {
                    one(build_prefill_attn_layer_graph(&spec, t, max_ctx, nch, &elf_hashes))?;
                }
                moe_rt::build_widths(&spec, prefill_tile, &widths, &api, &cache, &driver_version, cfg.verbose)?;
            } else {
                later = keys.iter().filter(|k| k.0 < prefill_tile).count();
            }
            crate::engine::prefill_shapes::report(
                "qwen3.5 moe",
                max_ctx,
                keys.len() - later,
                &[(
                    later,
                    format!(
                        "last tiles of 1..{prefill_tile} rows at each chunk count (a calibration load runs a prompt's last rows unpadded; embed, layer and routed-expert recipes per width)"
                    ),
                )],
            );
        }
        let samp_eager: Vec<u64> = if cfg.spec.is_none() && max_chunks <= 8 {
            (1..=max_chunks).collect()
        } else if max_chunks > 1 {
            vec![1, max_chunks]
        } else {
            vec![1]
        };
        let samp = samp_rt::SampRt::prepare(
            &spec,
            &kenv,
            &elf_hashes,
            max_ctx,
            &samp_eager,
            &api,
            &cache,
            &driver_version,
            true,
        )?;
        for &nch in spec_chunks {
            if !chunk_counts.contains(&nch) {
                return Err(format!(
                    "--build-cache-chunks {nch}: this context has recipes for 1..={max_chunks} chunks{}",
                    if chunk_counts.len() as u64 == max_chunks {
                        String::new()
                    } else {
                        format!(
                            " (every count up to {}, then {:?})",
                            crate::core::chunks::FINE_CHUNKS,
                            &chunk_counts[crate::core::chunks::FINE_CHUNKS as usize..]
                        )
                    }
                ));
            }
        }
        let specdec = match &cfg.spec {
            Some(sc) => {
                // (a load of several lanes takes the lanes' verify form and ring-held widths)
                let step_opts = {
                    let mut o = cfg.step.clone();
                    o.gdn_verify = crate::engine::lane_verify(&cfg.step, n_lanes as u64);
                    o
                };
                let effective = if n_lanes > 1 {
                    let mut lw = sc.clone();
                    let narrow =
                        crate::core::lanes::lane_width(sc.draft_k.iter().copied()).unwrap_or(1);
                    let wide =
                        crate::core::lanes::lane_width_wide(sc.draft_k.iter().copied())
                            .unwrap_or(narrow);
                    let replay =
                        step_opts.gdn_verify == crate::engine::step_opts::GdnVerify::Replay;
                    let ring = crate::core::lanes::lane_ring_rows(narrow + 1, wide + 1, replay);
                    lw.draft_k = vec![narrow, crate::core::lanes::lane_wide_held(narrow, wide, ring)];
                    lw.draft_k.dedup();
                    lw
                } else {
                    sc.clone()
                };
                let rt = spec::SpecRuntime::prepare(
                    &effective,
                    &spec,
                    &kenv,
                    &elf_hashes,
                    max_ctx,
                    max_chunks,
                    prefill_tile,
                    &api,
                    &cache,
                    &driver_version,
                    true,
                    samp.is_some(),
                    // the chunk counts between the first and the last are chosen below
                    false,
                    &step_opts,
                    n_lanes as u64,
                )?;
                // the drafter's own recipes of every chunk count (cheap; first use is inside a request),
                // with the image forms when the load plans a vision tower
                let image = cfg.vision_plan_patches() > 0;
                for &nch in &chunk_counts {
                    for gb in rt.lazy_drafter_graphs(&spec, prefill_tile, nch, image) {
                        one(gb)?;
                    }
                }
                // and those of the narrower tiles a prompt's last rows run
                let pads = q3_tile_pads(cfg.fp8_calibrate || cfg.kv_calibrate, has_gdn, false);
                if pads {
                    for (t, nch) in q3_tile_keys(max_ctx, prefill_tile, max_chunks, true) {
                        if t < prefill_tile {
                            for gb in rt.prefill_ctx_graphs(&spec, prefill_tile, t, nch, image) {
                                one(gb)?;
                            }
                        }
                    }
                }
                // later chunk counts of the speculative steps (a load compiles them on first use)
                let (keys, sampled_family) = rt.loaded_step_keys();
                for &nch in spec_chunks {
                    for &key in &keys {
                        // (a wide step under --draft-full-rows does not run at this chunk count)
                        if !rt.step_runs_at(key, nch) {
                            continue;
                        }
                        one(rt.lazy_step_graph(&spec, nch, key, false))?;
                        if sampled_family {
                            one(rt.lazy_step_graph(&spec, nch, key, true))?;
                        }
                    }
                }
                Some(rt)
            }
            None => None,
        };
        if n_lanes > 1 && specdec.as_ref().is_some_and(|sd| sd.keeps_history()) {
            return Err(
                "--draft-lookup: the lanes' steps keep no token history; use it with one stream".into(),
            );
        }
        if n_lanes > 1 && specdec.as_ref().is_some_and(|sd| sd.rows_limited()) {
            return Err(
                "--draft-full-rows: the lanes' batched steps have no row limit by context length; use it with one stream"
                    .into(),
            );
        }
        if n_lanes > 1 {
            let has_vision = cfg.vision_plan_patches() > 0 && spec.has_vision;
            let has_rope = build_decode_step_graph(&spec, max_ctx, 1, &elf_hashes)
                .find_persistent_tensor("rope_c")
                .is_some();
            let two_forms = crate::engine::rope::RopePlan::new(&spec.rope_facts(), cfg.rope_scaling)?.two_forms(max_ctx);
            let per_lane_rope =
                crate::engine::qwen3::use_per_lane_rope(n_lanes, has_vision || two_forms, has_rope);
            let (family, lane_sampler, k0) = match specdec.as_ref() {
                Some(sd) => (
                    lanes_rt::LaneFamily::Spec(sd.lane_graph(per_lane_rope)),
                    samp.is_some() && sd.handles_sampled(),
                    Some((
                        lanes_rt::LaneFamily::k0(&elf_hashes, &kenv, samp.is_some(), per_lane_rope)?,
                        samp.is_some(),
                    )),
                ),
                None => (
                    lanes_rt::LaneFamily::k0(&elf_hashes, &kenv, samp.is_some(), per_lane_rope)?,
                    samp.is_some(),
                    None,
                ),
            };
            let lane_plan = lanes_rt::LanePlan::prepare(
                n_lanes,
                &spec,
                max_ctx,
                max_chunks,
                family,
                lane_sampler,
                k0,
                &|name| {
                    is_weight_or_table(name)
                        || specdec.as_ref().is_some_and(|sd| sd.is_weight(name))
                },
                &api,
                &cache,
                &driver_version,
                true,
                spec_chunks.is_empty(),
                false,
            )?;
            if !spec_chunks.is_empty() {
                lane_plan.compile_chunks(
                    &spec,
                    max_ctx,
                    max_chunks,
                    spec_chunks,
                    &api,
                    &cache,
                    &driver_version,
                    true,
                )?;
            }
        }
        Ok(())
    })();
    // SAFETY: every recipe handle of this function is dropped; no device was acquired.
    unsafe {
        (api.syn_destroy)();
    }
    res?;
    eprintln!(
        "[gaudium] build-cache: done in {:.1}s ({} compiled, {} already cached among the listed recipes; the sampler and speculative runtimes report theirs above)",
        t_start.elapsed().as_secs_f64(),
        n[0],
        n[1]
    );
    Ok(())
}

fn r_name(gb: &GraphBuilder) -> String {
    gb.recipe_name().to_string()
}

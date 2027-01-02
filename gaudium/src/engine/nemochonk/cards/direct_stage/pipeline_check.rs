//! The check of the multi-user pipeline and its drafters (`--nemochonk-pipeline-check`).

use super::*;

/// Helper: runs a list of `(prompt, params, cancel_after_tokens)` jobs through `serve_pipelined`
/// and returns `(reports, streamed_tokens_per_job, stats)`.
fn run_scheduled_jobs(
    cluster: &mut CardCluster,
    cfg: SchedulerConfig,
    specs: Vec<(Vec<i32>, GenParams, Option<usize>)>,
) -> Result<(Vec<Result<GenReport, String>>, Vec<Vec<i32>>, crate::engine::nemochonk::runtime::scheduler::ScheduleStats), String> {
    let n_jobs = specs.len();
    let results: Vec<Arc<Mutex<Option<Result<GenReport, String>>>>> =
        (0..n_jobs).map(|_| Arc::new(Mutex::new(None))).collect();
    let streamed: Vec<Arc<Mutex<Vec<i32>>>> =
        (0..n_jobs).map(|_| Arc::new(Mutex::new(Vec::new()))).collect();

    let mut jobs = Vec::with_capacity(n_jobs);
    for (idx, (prompt, params, cancel_after)) in specs.into_iter().enumerate() {
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_cb = Arc::clone(&cancel);
        let res_slot = Arc::clone(&results[idx]);
        let tok_slot = Arc::clone(&streamed[idx]);
        let seen = Arc::new(AtomicUsize::new(0));
        jobs.push(LaneJob {
            id: (idx + 1) as u64,
            prompt,
            images: None,
            audio: None,
            params,
            cancel,
            out: Box::new(move |ev| {
                if let Some(t) = ev.as_token() {
                    tok_slot.lock().unwrap().push(t);
                    let c = seen.fetch_add(1, Ordering::Relaxed) + 1;
                    if let Some(limit) = cancel_after {
                        if c >= limit {
                            cancel_cb.store(true, Ordering::Relaxed);
                        }
                    }
                } else if let LaneOut::Done(done) = ev {
                    *res_slot.lock().unwrap() = Some(done.report);
                }
            }),
        });
    }

    let stats = serve_pipelined(cluster, &mut NullDrafter, cfg, jobs)?;
    let reps: Vec<Result<GenReport, String>> = results
        .into_iter()
        .enumerate()
        .map(|(i, r)| {
            r.lock()
                .unwrap()
                .take()
                .unwrap_or_else(|| Err(format!("job {i} missing LaneOut::Done")))
        })
        .collect();
    let toks: Vec<Vec<i32>> = streamed
        .into_iter()
        .map(|s| std::mem::take(&mut *s.lock().unwrap()))
        .collect();
    Ok((reps, toks, stats))
}

/// CLI entry point (`--nemochonk-pipeline-check`):
/// Qualifies on 1..=N real cards:
/// 1. Per-stage step breakdown (with transport verification OFF by default; enable `GAUDIUM_NEMO_PROFILE=1`),
/// 2. Milestone 4: 4 concurrent users across 4 cards (long prompt beside short replies + live
///    cancellation + streaming + all-4-card pipeline depth),
/// 3. Milestone 5: Built-in 3-deep MTP + shared `SuffixLookup` prompt lookup token-for-token
///    identical to `K = 0` under BOTH greedy and seeded sampling (`seed=42, temp=0.7, top_p=0.9`),
///    both single-user and 4-user concurrent, plus optional `GDMTAPS1` tap capture.
pub fn run_pipeline_check(args: &[String]) -> Result<(), String> {
    let mut model_dir: Option<PathBuf> = None;
    let mut kernels_dir: Option<PathBuf> = None;
    let mut h6_path: Option<PathBuf> = None;
    let mut ref_dirs: Vec<PathBuf> = Vec::new();
    let mut cards_arg: Option<String> = None;
    let mut max_ctx: u64 = 131_072;
    let mut lanes: usize = 4;
    let mut gen_steps: usize = 16;
    let mut verify_transport = false;
    let mut skip_multi = false;
    let mut skip_mtp = false;
    let mut tap_out: Option<PathBuf> = None;
    let mut tap_blocks: Vec<usize> = vec![0, 15, 28, 41];
    let mut bench_prefill_lens: Vec<usize> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model_dir = Some(PathBuf::from(args.get(i).ok_or("--model needs path")?));
            }
            "--kernels" => {
                i += 1;
                kernels_dir = Some(PathBuf::from(args.get(i).ok_or("--kernels needs path")?));
            }
            "--h6" => {
                i += 1;
                h6_path = Some(PathBuf::from(args.get(i).ok_or("--h6 needs path")?));
            }
            "--ref" => {
                i += 1;
                ref_dirs.push(PathBuf::from(args.get(i).ok_or("--ref needs path")?));
            }
            "--cards" => {
                i += 1;
                cards_arg = Some(args.get(i).ok_or("--cards needs PCI list")?.clone());
            }
            "--max-ctx" => {
                i += 1;
                max_ctx = args.get(i).ok_or("--max-ctx needs int")?.parse().map_err(|_| "bad --max-ctx")?;
            }
            "--lanes" => {
                i += 1;
                lanes = args.get(i).ok_or("--lanes needs int")?.parse().map_err(|_| "bad --lanes")?;
            }
            "--gen" => {
                i += 1;
                gen_steps = args.get(i).ok_or("--gen needs int")?.parse().map_err(|_| "bad --gen")?;
            }
            "--verify-transport" => verify_transport = true,
            "--skip-multi" => skip_multi = true,
            "--skip-mtp" => skip_mtp = true,
            "--tap-out" => {
                i += 1;
                tap_out = Some(PathBuf::from(args.get(i).ok_or("--tap-out needs dir")?));
            }
            "--tap-blocks" => {
                i += 1;
                let s = args.get(i).ok_or("--tap-blocks needs csv")?;
                tap_blocks = s
                    .split(',')
                    .map(|p| p.trim().parse::<usize>().map_err(|_| format!("bad block id {p}")))
                    .collect::<Result<Vec<_>, _>>()?;
            }
            "--bench-prefill" => {
                i += 1;
                let s = args.get(i).ok_or("--bench-prefill needs csv")?;
                for p in s.split(',') {
                    let v: usize = p
                        .trim()
                        .parse()
                        .map_err(|_| format!("bad --bench-prefill len '{p}'"))?;
                    if v == 0 {
                        return Err("--bench-prefill lengths must be > 0".into());
                    }
                    bench_prefill_lens.push(v);
                }
            }
            other => return Err(format!("unknown {PIPELINE_CHECK_FLAG} argument '{other}'")),
        }
        i += 1;
    }

    let model_dir = model_dir.ok_or("pass --model <dir>")?;
    // (as the engine sets it: without the vocabulary no sampled step comes as lists)
    let vocab_size = NemoChonkSpec::from_dir(&model_dir).map_err(|e| e.to_string())?.vocab_size as usize;
    let kernels_dir = kernels_dir.ok_or("pass --kernels <dir>")?;
    let h6_path = h6_path.ok_or("pass --h6 <path>")?;
    let h6_bytes = direct_load::load_h6(&h6_path).map_err(|e| e.to_string())?;
    let raw_pcis = match cards_arg {
        Some(s) => s,
        None => std::env::var("IG_PCI")
            .map_err(|_| "pass --cards PCI0,... or run inside an ig-nemo job with IG_PCI set".to_string())?
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(","),
    };

    // Load reference prompts (or synthesize clean prompts if none passed).
    let mut prompts: Vec<(String, Vec<i32>, Option<Vec<i32>>)> = Vec::new();
    for rd in &ref_dirs {
        let name = rd
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| rd.display().to_string());
        let (pt, gt) = read_meta_prompt_tokens(rd)?;
        prompts.push((name, pt, Some(gt)));
    }
    if prompts.is_empty() {
        prompts.push(("capital_default".into(), vec![1, 1327, 7493, 1307, 6506, 1398], None));
    }

    let tap_cfg = match &tap_out {
        Some(dir) => {
            let spec = NemoChonkSpec::from_dir(&model_dir).map_err(|e| e.to_string())?;
            let kv_fmt = spec.default_state_opts(max_ctx, lanes.max(4) as u64).kv_format;
            Some(TapCaptureConfig {
                dir: dir.clone(),
                block_indices: tap_blocks,
                hidden_dim: spec.dim as u32,
                n_kv_heads: spec.n_kv_heads as u32,
                gq: (spec.n_heads / spec.n_kv_heads.max(1)) as u32,
                head_dim: spec.head_dim as u32,
                kv_elem_bytes: match kv_fmt {
                    crate::engine::nemochonk::spec::KvCacheFormat::Bf16 => 2,
                    _ => 1,
                },
            })
        }
        None => None,
    };

    let prefill_buckets = prefill_buckets_from_env()?;
    let mask_tail = mask_tail_from_env()?;
    let tile_policy = resolve_prefill_tile_policy()?;
    let options = PrefillOptions::from_env()?;
    let n_cards = parse_pci_list(&raw_pcis)?.len();
    let pipe_spec = NemoChonkSpec::from_dir(&model_dir).map_err(|e| e.to_string())?;
    let tile_rows =
        arena_tile_rows(tile_policy, &pipe_spec, n_cards, max_ctx, lanes.max(4), options)?;
    let (mut cluster, _placement) = spawn_live_cluster(&LiveClusterLaunch {
        model_dir,
        kernels_dir,
        h6_bytes,
        raw_pcis,
        max_ctx,
        lanes: lanes.max(4),
        max_step_rows: 8,
        tile_rows,
        include_mtp: true,
        verify_transport,
        transport_kind: TransportKind::HostMemory,
        allow_network_firmware: false,
        tap_cfg,
        live_tag_prefix: crate::live_report::job_tag("nemochonk-pipe"),
        kv_format: None,
        indexer_format: None,
        vision_max_patches: 0,
        settings: FormatSettings::from_env(),
        wide_profile: None,
        preserve_sram_b: false,
        flash_single_wide: false,
        auto_narrow: false,
    })?;
    let world_size = cluster.world_size();
    let sched = || SchedulerConfig {
        vocab_size,
        prefill_buckets,
        mask_tail,
        ..SchedulerConfig::for_cluster(lanes.max(4), max_ctx, tile_rows, world_size)
            .with_adaptive_tile(tile_policy.is_auto())
            .with_tiles(options.tiles)
    };

    let greedy_params = |max_new: usize| GenParams {
        max_new: max_new as u64,
        temperature: 0.0,
        top_k: 0,
        top_p: 1.0,
        seed: 42,
        stop_on_eos: true,
        extra_eos_ids: vec![2],
        ..GenParams::default()
    };
    let seeded_params = |max_new: usize, seed: u64| GenParams {
        max_new: max_new as u64,
        temperature: 0.7,
        top_k: 50,
        top_p: 0.9,
        seed,
        stop_on_eos: true,
        extra_eos_ids: vec![2],
        ..GenParams::default()
    };

    let run_res: Result<(), String> = (|| {
        // ===================================================================
        // Phase 0: Reusable Prepared-Program Cache Bit-Exact Parity & A/B Speed
        //   Proves cached joined DAGs match freshly prepared DAGs with 0 differing
        //   FP32 logit bits across 12 T=1 steps (crossing the 16-token GDP boundary)
        //   + 1 T=4 speculative verify step, then measures matched K=0 & MTP-3 speed!
        // ===================================================================
        {
            println!("\n=== Phase 0: Decode-Cache Bit-Exact Parity & Matched A/B Speed ({world_size} card(s)) ===");
            let (p0_name, p0_toks, _) = &prompts[0];
            let mut seq = 10_000u64;

            let run_parity_trace = |cluster: &mut CardCluster,
                                    enable_cache: bool,
                                    seq: &mut u64|
             -> Result<(Vec<i32>, Vec<Vec<f32>>), String> {
                cluster.set_decode_cache(enable_cache)?;
                cluster.reset_lane(0)?;
                *seq += 1;
                let tile_res = cluster.run_tile(
                    *seq,
                    p0_toks,
                    TileArgs {
                        lane: 0,
                        start_pos: 0,
                        active_rows: p0_toks.len() as u32,
                        tile_rows,
                    },
                )?;
                let mut cur_tok = tile_res
                    .output_token
                    .ok_or("parity prefill returned no first token")?;
                let mut pos = p0_toks.len() as u64;
                let mut toks_out = vec![cur_tok];
                let mut logits_all = Vec::new();
                // 12 consecutive T=1 steps (pos 6..18 crosses the 16-token GDP boundary).
                for _ in 0..12 {
                    *seq += 1;
                    let (st, lg) = cluster.run_step_with_logits(
                        *seq,
                        &[cur_tok],
                        &[LaneStepSlice {
                            lane: 0,
                            row_offset: 0,
                            row_count: 1,
                            start_pos: pos,
                        }],
                        false,
                        true,
                    )?;
                    cur_tok = st.output_tokens[0];
                    toks_out.push(cur_tok);
                    logits_all.push(lg);
                    pos += 1;
                }
                // 1 speculative T=4 verify step with snapshot_for_rollback=true (pos 18..22).
                let ver_in = vec![cur_tok, toks_out[1], toks_out[2], toks_out[3]];
                *seq += 1;
                let (st4, lg4) = cluster.run_step_with_logits(
                    *seq,
                    &ver_in,
                    &[LaneStepSlice {
                        lane: 0,
                        row_offset: 0,
                        row_count: 4,
                        start_pos: pos,
                    }],
                    true,
                    true,
                )?;
                toks_out.extend_from_slice(&st4.output_tokens);
                logits_all.push(lg4);
                Ok((toks_out, logits_all))
            };

            let (fresh_toks, fresh_logits) = run_parity_trace(&mut cluster, false, &mut seq)?;
            let (cached_toks, cached_logits) = run_parity_trace(&mut cluster, true, &mut seq)?;
            if cached_toks != fresh_toks {
                return Err(format!(
                    "Phase 0 parity FAILED ({p0_name}): cached tokens {:?} != fresh {:?}",
                    cached_toks, fresh_toks
                ));
            }
            let mut total_vals = 0usize;
            let mut diff_bits = 0usize;
            let mut max_abs = 0.0f32;
            for (step_i, (a, b)) in fresh_logits.iter().zip(cached_logits.iter()).enumerate() {
                if a.len() != b.len() {
                    return Err(format!(
                        "Phase 0 step {step_i}: logits len mismatch {} != {}",
                        b.len(),
                        a.len()
                    ));
                }
                for (&x, &y) in a.iter().zip(b.iter()) {
                    total_vals += 1;
                    if x.to_bits() != y.to_bits() {
                        diff_bits += 1;
                        let d = (x - y).abs();
                        if d > max_abs {
                            max_abs = d;
                        }
                    }
                }
            }
            println!(
                "  [BIT-PARITY {p0_name}] 12xT=1 + 1xT=4 verify (crossing pos=16): {}/{} tokens EXACT | {diff_bits}/{total_vals} differing FP32 logit bits (max_abs={max_abs:.6e})",
                cached_toks.len(),
                fresh_toks.len(),
            );
            if diff_bits != 0 {
                return Err(format!(
                    "Phase 0 decode-cache bit-parity FAILED: {diff_bits}/{total_vals} differing FP32 logit bits (max_abs={max_abs:.6e})"
                ));
            }

            // Matched A/B speed benchmark (24 tok on capital, K=0 and MTP-3): fresh vs cached!
            let ab_toks = 24usize;
            let cfg_k0_ab = sched();
            let cfg_mtp_ab = cfg_k0_ab.with_builtin_mtp(3, 4).with_adaptive_depth(false);

            cluster.set_decode_cache(false)?;
            let (r_fk0, _, _) = run_scheduled_jobs(&mut cluster, cfg_k0_ab, vec![(p0_toks.clone(), greedy_params(ab_toks), None)])?;
            let fk0 = r_fk0[0].as_ref().map_err(|e| format!("A/B fresh K=0: {e}"))?;
            let (r_fmtp, _, _) = run_scheduled_jobs(&mut cluster, cfg_mtp_ab, vec![(p0_toks.clone(), greedy_params(ab_toks), None)])?;
            let fmtp = r_fmtp[0].as_ref().map_err(|e| format!("A/B fresh MTP-3: {e}"))?;

            cluster.set_decode_cache(true)?;
            // Warm cache once (compiles T=1 and T=4), then measure steady-state hits!
            let (r_wk0, _, _) = run_scheduled_jobs(&mut cluster, cfg_k0_ab, vec![(p0_toks.clone(), greedy_params(ab_toks), None)])?;
            let wk0 = r_wk0[0].as_ref().map_err(|e| format!("A/B cached warm K=0: {e}"))?;
            let (r_ck0, _, _) = run_scheduled_jobs(&mut cluster, cfg_k0_ab, vec![(p0_toks.clone(), greedy_params(ab_toks), None)])?;
            let ck0 = r_ck0[0].as_ref().map_err(|e| format!("A/B cached steady K=0: {e}"))?;
            let (r_wmtp, _, _) = run_scheduled_jobs(&mut cluster, cfg_mtp_ab, vec![(p0_toks.clone(), greedy_params(ab_toks), None)])?;
            let wmtp = r_wmtp[0].as_ref().map_err(|e| format!("A/B cached warm MTP-3: {e}"))?;
            let (r_cmtp, _, _) = run_scheduled_jobs(&mut cluster, cfg_mtp_ab, vec![(p0_toks.clone(), greedy_params(ab_toks), None)])?;
            let cmtp = r_cmtp[0].as_ref().map_err(|e| format!("A/B cached steady MTP-3: {e}"))?;

            if wk0.generated_tokens != fk0.generated_tokens
                || ck0.generated_tokens != fk0.generated_tokens
                || wmtp.generated_tokens != fk0.generated_tokens
                || cmtp.generated_tokens != fk0.generated_tokens
                || fmtp.generated_tokens != fk0.generated_tokens
            {
                return Err("Phase 0 A/B token mismatch between fresh and cached runs".into());
            }
            println!(
                "  [A/B K=0   ({ab_toks} tok)] fresh {:.2} tok/s ({:.2} ms/step) -> cached steady {:.2} tok/s ({:.2} ms/step) | {:.2}x speedup (warm {:.2} tok/s)",
                fk0.decode_tok_s, fk0.ms_per_step, ck0.decode_tok_s, ck0.ms_per_step,
                fk0.ms_per_step / ck0.ms_per_step.max(1e-6), wk0.decode_tok_s,
            );
            println!(
                "  [A/B MTP-3 ({ab_toks} tok)] fresh {:.2} tok/s ({:.2} ms/step, {:.2} tok/launch) -> cached steady {:.2} tok/s ({:.2} ms/step, {:.2} tok/launch) | {:.2}x speedup (warm {:.2} tok/s)",
                fmtp.decode_tok_s, fmtp.ms_per_step, fmtp.tokens_per_launch,
                cmtp.decode_tok_s, cmtp.ms_per_step, cmtp.tokens_per_launch,
                cmtp.decode_tok_s / fmtp.decode_tok_s.max(1e-6), wmtp.decode_tok_s,
            );
            // Finding 9: measure draft depths 1, 2, 3 in one load (all token-for-token == K=0).
            for d_sweep in [1usize, 2] {
                let cfg_d = cfg_k0_ab
                    .with_builtin_mtp(d_sweep, d_sweep + 1)
                    .with_adaptive_depth(false);
                let (r_d, _, _) = run_scheduled_jobs(&mut cluster, cfg_d, vec![(p0_toks.clone(), greedy_params(ab_toks), None)])?;
                let rd = r_d[0].as_ref().map_err(|e| format!("A/B cached MTP-{d_sweep}: {e}"))?;
                if rd.generated_tokens != fk0.generated_tokens {
                    return Err(format!("Phase 0 MTP-{d_sweep} diverged from K=0"));
                }
                println!(
                    "  [A/B MTP-{d_sweep} ({ab_toks} tok)] cached {:.2} tok/s ({:.2} ms/step, {:.2} tok/launch, accepted={}/{})",
                    rd.decode_tok_s, rd.ms_per_step, rd.tokens_per_launch, rd.draft_accepted, rd.drafted,
                );
            }
        }

        // ===================================================================
        // Phase C (optional `--bench-prefill <csv>`): Pipelined Wide Prefill
        //   Streams `1,024`-token tiles overlapped across all N cards via
        //   `serve_pipelined` (with cached `WideMoeSchedule`), measuring both
        //   cold-cache (first compile) and warm-cache reading throughput, plus
        //   verifying that a concurrent writing user still gets interleaved steps!
        // ===================================================================
        if !bench_prefill_lens.is_empty() {
            println!(
                "\n=== Phase C: Pipelined Wide Prefill Benchmark ({world_size} card(s), tile_rows={tile_rows}) ==="
            );
            cluster.set_decode_cache(true)?;
            let cfg_pre = sched();
            let mut last_long_toks: Option<Vec<i32>> = None;
            let mut last_long_first_tok: Option<i32> = None;
            let mut last_long_warm_tok_s: Option<f64> = None;
            for &plen in &bench_prefill_lens {
                if plen as u64 >= max_ctx {
                    return Err(format!(
                        "--bench-prefill len {plen} >= max_ctx {max_ctx}"
                    ));
                }
                let mut toks = Vec::with_capacity(plen);
                let mut src_i = 0usize;
                while toks.len() < plen {
                    toks.extend_from_slice(&prompts[src_i % prompts.len()].1);
                    src_i += 1;
                }
                toks.truncate(plen);

                // First pass (compiles wide_moe_cache on tile 0; tiles 1..N overlap & hit cache!)
                let t0 = Instant::now();
                let (reps, _, stats) = run_scheduled_jobs(
                    &mut cluster,
                    cfg_pre,
                    vec![(toks.clone(), greedy_params(1), None)],
                )?;
                let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                let rep = reps[0]
                    .as_ref()
                    .map_err(|e| format!("prefill len {plen} cold: {e}"))?;
                let first_tok = *rep
                    .generated_tokens
                    .first()
                    .ok_or_else(|| format!("prefill len {plen} returned no token"))?;
                let tok_s = (plen as f64) / (wall_ms / 1e3).max(1e-9);
                println!(
                    "  [PREFILL len={plen:5} pass1] wall={wall_ms:8.2} ms | {tok_s:7.1} tok/s | tiles={} peak_depth={} | first_tok={first_tok}",
                    stats.total_tiles, stats.peak_pipeline_depth
                );

                // Second pass on multi-tile prompts: measures steady warm-cache pipelined reading!
                if plen >= (tile_rows as usize) * 2 {
                    let t1 = Instant::now();
                    let (reps2, _, stats2) = run_scheduled_jobs(
                        &mut cluster,
                        cfg_pre,
                        vec![(toks.clone(), greedy_params(1), None)],
                    )?;
                    let wall2_ms = t1.elapsed().as_secs_f64() * 1e3;
                    let rep2 = reps2[0]
                        .as_ref()
                        .map_err(|e| format!("prefill len {plen} warm: {e}"))?;
                    let first_tok2 = *rep2
                        .generated_tokens
                        .first()
                        .ok_or_else(|| format!("prefill len {plen} warm returned no token"))?;
                    if first_tok2 != first_tok {
                        return Err(format!(
                            "Phase C prefill len {plen} warm first_tok {first_tok2} != cold {first_tok}"
                        ));
                    }
                    let tok_s2 = (plen as f64) / (wall2_ms / 1e3).max(1e-9);
                    println!(
                        "  [PREFILL len={plen:5} warm ] wall={wall2_ms:8.2} ms | {tok_s2:7.1} tok/s | tiles={} peak_depth={} | first_tok={first_tok2} (EXACT)",
                        stats2.total_tiles, stats2.peak_pipeline_depth
                    );
                    if world_size >= 4 && plen >= (tile_rows as usize) * 4 && stats2.peak_pipeline_depth < 4 {
                        return Err(format!(
                            "Phase C pipelined prefill expected peak_depth >= 4, got {}",
                            stats2.peak_pipeline_depth
                        ));
                    }
                    last_long_toks = Some(toks);
                    last_long_first_tok = Some(first_tok);
                    last_long_warm_tok_s = Some(tok_s2);
                }
            }

            // A writer beside a reader: the writer keeps at least half its speed, both get the
            // tokens they get alone, and the line says what the reader pays. Without and with drafts.
            if let (Some(long_toks), Some(want_long_tok), Some(solo_read)) =
                (last_long_toks, last_long_first_tok, last_long_warm_tok_s)
            {
                let (short_name, short_toks, _) = &prompts[0];
                let mut kinds = vec![("K=0", cfg_pre)];
                if !skip_mtp {
                    kinds.push(("MTP-3", cfg_pre.with_builtin_mtp(3, 4)));
                }
                for (kind, cfg) in kinds {
                    let writer = || (short_toks.clone(), greedy_params(96), None);
                    let (alone, _, _) = run_scheduled_jobs(&mut cluster, cfg, vec![writer()])?;
                    let alone = alone[0].as_ref().map_err(|e| format!("Phase C writer alone: {e}"))?;
                    let (both, _, stats_m) = run_scheduled_jobs(
                        &mut cluster,
                        cfg,
                        vec![(long_toks.clone(), greedy_params(1), None), writer()],
                    )?;
                    let [reader, writer] = &both[..] else {
                        return Err("Phase C read+write: two reports expected".into());
                    };
                    let reader = reader.as_ref().map_err(|e| format!("Phase C reader: {e}"))?;
                    let writer = writer.as_ref().map_err(|e| format!("Phase C writer: {e}"))?;
                    if reader.generated_tokens.first().copied() != Some(want_long_tok) {
                        return Err(format!("Phase C {kind}: the reader's token changed beside a writer"));
                    }
                    if writer.generated_tokens != alone.generated_tokens {
                        return Err(format!(
                            "Phase C {kind}: writer ({short_name}) beside a reader wrote {:?}, alone {:?}",
                            writer.generated_tokens, alone.generated_tokens
                        ));
                    }
                    println!(
                        "  [PREFILL+DECODE mix {kind}] writer({short_name}) {:.2} tok/s, alone {:.2} = {:.0} % ({} toks EXACT, TTFT {:.0} ms) | reader {:.1} tok/s, alone {solo_read:.1}, loss {:.1} % | tiles={} peak_depth={}",
                        writer.decode_tok_s,
                        alone.decode_tok_s,
                        100.0 * writer.decode_tok_s / alone.decode_tok_s,
                        writer.generated_tokens.len(),
                        writer.ttft_ms,
                        reader.prefill_tok_s,
                        100.0 * (1.0 - reader.prefill_tok_s / solo_read),
                        stats_m.total_tiles,
                        stats_m.peak_pipeline_depth,
                    );
                }
            }
        }

        // ===================================================================
        // Phase A (Milestone 4): 4 concurrent users across N cards
        //   - User 0: long prompt (192 tokens = 3 x 64-row tiles)
        //   - User 1: short prompt #0 (capital / 6 tok)
        //   - User 2: prompt #1 (chat_math_low / 27 tok) CANCELLED live after 4 tokens!
        //   - User 3: prompt #2 (chat_sys_high / 32 tok)
        // ===================================================================
        if !skip_multi {
            println!("\n=== Phase A (Milestone 4): 4 concurrent users across {world_size} card(s) ===");
            let p0_base = &prompts[0].1;
            let mut long_prompt = Vec::with_capacity(192);
            while long_prompt.len() < 192 {
                long_prompt.extend_from_slice(p0_base);
            }
            long_prompt.truncate(192);
            let p1 = prompts[0].1.clone();
            let p1_ref = prompts[0].2.clone();
            let p2 = prompts[1 % prompts.len()].1.clone();
            let p3 = prompts[2 % prompts.len()].1.clone();
            let p3_ref = prompts[2 % prompts.len()].2.clone();

            let phase_a_gen = gen_steps.min(16);
            let cfg_multi = sched();
            let t0 = Instant::now();
            let (reps, streamed, stats) = run_scheduled_jobs(
                &mut cluster,
                cfg_multi,
                vec![
                    (long_prompt, greedy_params(12), None),
                    (p1, greedy_params(phase_a_gen), None),
                    (p2, greedy_params(phase_a_gen), Some(4)),
                    (p3, greedy_params(phase_a_gen), None),
                ],
            )?;
            let wall_s = t0.elapsed().as_secs_f64();
            println!(
                "  4-user batch finished in {wall_s:.2} s | peak_pipeline_depth={} | tiles={} decode_steps={} hops={}",
                stats.peak_pipeline_depth, stats.total_tiles, stats.total_decode_steps, stats.total_hops
            );
            if stats.peak_pipeline_depth < world_size.min(4) {
                return Err(format!(
                    "expected peak_pipeline_depth >= {}, got {}",
                    world_size.min(4),
                    stats.peak_pipeline_depth
                ));
            }
            // User 2 MUST have cancelled cleanly.
            match &reps[2] {
                Err(msg) if msg.contains("cancelled") => {
                    println!(
                        "  [user 2 cancel] cleanly cancelled after {} streamed token(s)",
                        streamed[2].len()
                    );
                }
                Ok(r) if r.stopped_by_cancel => {
                    println!(
                        "  [user 2 cancel] cleanly stopped_by_cancel after {} token(s)",
                        r.generated_tokens.len()
                    );
                }
                other => {
                    return Err(format!("user 2 was expected to cancel cleanly, got {other:?}"));
                }
            }
            for (uid, maybe_ref) in [(0usize, None), (1usize, p1_ref.as_deref()), (3usize, p3_ref.as_deref())] {
                let rep = reps[uid]
                    .as_ref()
                    .map_err(|e| format!("multi-user job {uid} failed: {e}"))?;
                if streamed[uid] != rep.generated_tokens {
                    return Err(format!("user {uid} streamed tokens diverged from report"));
                }
                if let Some(rf) = maybe_ref {
                    let cmp_len = rf.len().min(rep.generated_tokens.len());
                    if rep.generated_tokens[..cmp_len] != rf[..cmp_len] {
                        return Err(format!(
                            "multi-user job {uid} diverged from CPU ref: got={:?} want={:?}",
                            &rep.generated_tokens[..cmp_len],
                            &rf[..cmp_len]
                        ));
                    }
                    println!(
                        "  [user {uid}] {cmp_len}/{cmp_len} EXACT vs ref | TTFT={:.1}ms decode={:.2} tok/s",
                        rep.ttft_ms, rep.decode_tok_s
                    );
                } else {
                    println!(
                        "  [user {uid} long-192] emitted {} toks | TTFT={:.1}ms prefill={:.1} tok/s decode={:.2} tok/s",
                        rep.generated_tokens.len(), rep.ttft_ms, rep.prefill_tok_s, rep.decode_tok_s
                    );
                }
            }
        }

        // ===================================================================
        // Phase B (Milestone 5): Built-in 3-deep MTP + Prompt Lookup == K=0
        //   - Greedy (temperature=0.0) on all prompts + repetitive lookup prompt
        //   - Seeded sampling (temperature=0.7, top_p=0.9, top_k=50, seed=42)
        //   - 4-user concurrent MTP-3 batch == single-user K=0!
        // ===================================================================
        if !skip_mtp {
            println!("\n=== Phase B (Milestone 5): 3-deep MTP + Prompt Lookup vs K=0 ({world_size} card(s)) ===");
            let cfg_k0 = sched();
            let cfg_mtp = cfg_k0.with_builtin_mtp(3, 4);

            // Include a repetitive prompt so SuffixLookup also fires alongside MTP-3!
            let mut test_prompts = prompts.clone();
            let base_p = &prompts[0].1;
            let mut rep_p = Vec::new();
            for _ in 0..3 {
                rep_p.extend_from_slice(base_p);
            }
            test_prompts.push(("lookup_repeat".into(), rep_p, None));

            let mut k0_greedy_all: Vec<Vec<i32>> = Vec::new();
            let seeds: [u64; 2] = [42, 1337];
            let mut k0_seeded_all: Vec<Vec<Vec<i32>>> = Vec::new();
            for (name, pt, maybe_ref) in &test_prompts {
                // 1. Greedy K=0 vs MTP-3+Lookup
                let (r_k0, _, _) = run_scheduled_jobs(
                    &mut cluster,
                    cfg_k0,
                    vec![(pt.clone(), greedy_params(gen_steps), None)],
                )?;
                let rep_k0 = r_k0[0].as_ref().map_err(|e| format!("{name} K=0 greedy: {e}"))?;

                let (r_mtp, _, _) = run_scheduled_jobs(
                    &mut cluster,
                    cfg_mtp,
                    vec![(pt.clone(), greedy_params(gen_steps), None)],
                )?;
                let rep_mtp = r_mtp[0].as_ref().map_err(|e| format!("{name} MTP-3 greedy: {e}"))?;

                if rep_mtp.generated_tokens != rep_k0.generated_tokens {
                    return Err(format!(
                        "{name} GREEDY MTP-3 != K=0!\n  K=0:   {:?}\n  MTP-3: {:?}",
                        rep_k0.generated_tokens, rep_mtp.generated_tokens
                    ));
                }
                if let Some(rf) = maybe_ref {
                    let cmp_len = rf.len().min(rep_mtp.generated_tokens.len());
                    if rep_mtp.generated_tokens[..cmp_len] != rf[..cmp_len] {
                        return Err(format!("{name} GREEDY MTP-3 != CPU ref"));
                    }
                }
                let mean_acc = if rep_mtp.launches > 0 {
                    rep_mtp.draft_accepted as f64 / rep_mtp.launches as f64
                } else {
                    0.0
                };
                println!(
                    "  [GREEDY {name}] EXACT {}/{} tok==K=0 | K=0 {:.2} tok/s ({:.1}ms/step) vs MTP-3 {:.2} tok/s ({:.1}ms/step) | accepted={}/{} ({:.2} acc/step, {:.2} tok/launch)",
                    rep_mtp.generated_tokens.len(),
                    rep_k0.generated_tokens.len(),
                    rep_k0.decode_tok_s,
                    rep_k0.ms_per_step,
                    rep_mtp.decode_tok_s,
                    rep_mtp.ms_per_step,
                    rep_mtp.draft_accepted,
                    rep_mtp.drafted,
                    mean_acc,
                    rep_mtp.tokens_per_launch,
                );
                k0_greedy_all.push(rep_k0.generated_tokens.clone());

                // 2. Multi-seed sampling K=0 vs MTP-3+Lookup (seeds 42 & 1337, temp=0.7, top_p=0.9)
                let mut per_seed = Vec::with_capacity(seeds.len());
                for &seed in &seeds {
                    let (rs_k0, _, ss_k0) = run_scheduled_jobs(
                        &mut cluster,
                        cfg_k0,
                        vec![(pt.clone(), seeded_params(gen_steps, seed), None)],
                    )?;
                    let reps_k0 = rs_k0[0]
                        .as_ref()
                        .map_err(|e| format!("{name} K=0 seeded({seed}): {e}"))?;

                    let (rs_mtp, _, ss_mtp) = run_scheduled_jobs(
                        &mut cluster,
                        cfg_mtp,
                        vec![(pt.clone(), seeded_params(gen_steps, seed), None)],
                    )?;
                    let reps_mtp = rs_mtp[0]
                        .as_ref()
                        .map_err(|e| format!("{name} MTP-3 seeded({seed}): {e}"))?;

                    if reps_mtp.generated_tokens != reps_k0.generated_tokens {
                        return Err(format!(
                            "{name} SEEDED({seed}) MTP-3 != K=0!\n  K=0:   {:?}\n  MTP-3: {:?}",
                            reps_k0.generated_tokens, reps_mtp.generated_tokens
                        ));
                    }
                    let smean_acc = if reps_mtp.launches > 0 {
                        reps_mtp.draft_accepted as f64 / reps_mtp.launches as f64
                    } else {
                        0.0
                    };
                    println!(
                        "  [SEEDED({seed}) {name}] EXACT {}/{} tok==K=0 | accepted={}/{} ({:.2} acc/step, {:.2} tok/launch)",
                        reps_mtp.generated_tokens.len(),
                        reps_k0.generated_tokens.len(),
                        reps_mtp.draft_accepted,
                        reps_mtp.drafted,
                        smean_acc,
                        reps_mtp.tokens_per_launch,
                    );
                    println!("    K=0 {}\n    MTP-3 {}", ss_k0.picks, ss_mtp.picks);
                    per_seed.push(reps_k0.generated_tokens.clone());
                }
                k0_seeded_all.push(per_seed);
            }

            // 2b. NemoChonk everyday default (`T = 1.0, min_p = 0.005`, seed = 42):
            //     verifies coupled Gumbel-max MTP-3 drafting matches K=0 token for token
            //     and reports coupled acceptance at T = 1.0!
            let default_t1_params = |max_new: usize, seed: u64| GenParams {
                max_new: max_new as u64,
                temperature: 1.0,
                top_k: 0,
                top_p: 1.0,
                min_p: 0.005,
                seed,
                stop_on_eos: true,
                extra_eos_ids: vec![2],
                ..GenParams::default()
            };
            for (name, pt, _) in prompts.iter().take(2) {
                let (rt_k0, _, st_k0) = run_scheduled_jobs(
                    &mut cluster,
                    cfg_k0,
                    vec![(pt.clone(), default_t1_params(gen_steps, 42), None)],
                )?;
                let rep_tk0 = rt_k0[0].as_ref().map_err(|e| format!("{name} K=0 T=1.0: {e}"))?;
                let (rt_mtp, _, st_mtp) = run_scheduled_jobs(
                    &mut cluster,
                    cfg_mtp,
                    vec![(pt.clone(), default_t1_params(gen_steps, 42), None)],
                )?;
                let rep_tmtp = rt_mtp[0].as_ref().map_err(|e| format!("{name} MTP-3 T=1.0: {e}"))?;
                if rep_tmtp.generated_tokens != rep_tk0.generated_tokens {
                    return Err(format!(
                        "{name} COUPLED T=1.0 MTP-3 != K=0!\n  K=0:   {:?}\n  MTP-3: {:?}",
                        rep_tk0.generated_tokens, rep_tmtp.generated_tokens
                    ));
                }
                let t1_acc = if rep_tmtp.launches > 0 {
                    rep_tmtp.draft_accepted as f64 / rep_tmtp.launches as f64
                } else {
                    0.0
                };
                println!(
                    "  [COUPLED T=1.0 min_p=0.005 {name}] EXACT {}/{} tok==K=0 | K=0 {:.2} tok/s vs MTP-3 {:.2} tok/s ({:.1}ms/step) | accepted={}/{} ({:.2} acc/step, {:.2} tok/launch)",
                    rep_tmtp.generated_tokens.len(),
                    rep_tk0.generated_tokens.len(),
                    rep_tk0.decode_tok_s,
                    rep_tmtp.decode_tok_s,
                    rep_tmtp.ms_per_step,
                    rep_tmtp.draft_accepted,
                    rep_tmtp.drafted,
                    t1_acc,
                    rep_tmtp.tokens_per_launch,
                );
                println!("    K=0 {}\n    MTP-3 {}", st_k0.picks, st_mtp.picks);
                if st_k0.picks.listed_rows == 0 || st_k0.picks.whole_rows + st_mtp.picks.whole_rows > 0 {
                    return Err(format!("{name} T=1.0: sampled steps came as whole rows, not as lists"));
                }
            }

            // 2c. Picks from the card's lists against picks from the whole FP32 rows of the same steps.
            for (name, pt, _) in prompts.iter().take(2) {
                let everyday = default_t1_params(gen_steps, 7);
                let penalties = crate::sampler_penalty::Penalties {
                    presence: 0.5,
                    repetition: 1.1,
                    ..crate::sampler_penalty::Penalties::for_vocab(vocab_size as u64)
                };
                for (kind, params) in [
                    ("T=1.0 min_p=0.005", everyday.clone()),
                    ("T=1.0 min_p=0.005 penalties", GenParams { penalties: penalties.clone(), ..everyday.clone() }),
                    ("T=0.7 top_k=50 top_p=0.9", seeded_params(gen_steps, 7)),
                    ("greedy penalties", GenParams { penalties, ..greedy_params(gen_steps) }),
                ] {
                    let mut of = |cfg: SchedulerConfig| -> Result<_, String> {
                        let (r, _, stats) = run_scheduled_jobs(&mut cluster, cfg, vec![(pt.clone(), params.clone(), None)])?;
                        let rep = r[0].as_ref().map_err(|e| format!("{name} {kind}: {e}"))?;
                        Ok((rep.generated_tokens.clone(), rep.decode_tok_s, stats.picks))
                    };
                    let (listed, fast, picks) = of(cfg_k0)?;
                    // (a scheduler that does not know the vocabulary asks for whole rows)
                    let (whole, slow, all) = of(SchedulerConfig { vocab_size: 0, ..cfg_k0 })?;
                    if listed != whole || all.listed_rows > 0 || picks.listed_rows == 0 {
                        return Err(format!("{name} {kind}: lists {listed:?} ({picks}), whole rows {whole:?} ({all})"));
                    }
                    println!("  [LISTS {name}, {kind}] EXACT {} tok==whole FP32 rows | {fast:.2} against {slow:.2} tok/s | {picks}", whole.len());
                }
            }

            // 3. Multi-user 4-lane concurrent MTP-3 batch (greedy) == single-user K=0!
            let multi_jobs: Vec<(Vec<i32>, GenParams, Option<usize>)> = (0..4)
                .map(|j| (test_prompts[j % test_prompts.len()].1.clone(), greedy_params(gen_steps), None))
                .collect();
            let (rm_mtp, _, mstats) = run_scheduled_jobs(&mut cluster, cfg_mtp, multi_jobs)?;
            for j in 0..4 {
                let rep = rm_mtp[j].as_ref().map_err(|e| format!("multi-MTP greedy user {j}: {e}"))?;
                let want = &k0_greedy_all[j % test_prompts.len()];
                if rep.generated_tokens != *want {
                    return Err(format!(
                        "multi-user MTP-3 greedy user {j} diverged from single-user K=0!\n  got:  {:?}\n  want: {:?}",
                        rep.generated_tokens, want
                    ));
                }
            }
            println!(
                "  [MULTI-USER MTP-3 GREEDY] 4/4 concurrent users ({gen_steps} tok) 100% EXACT vs single-user K=0 (peak_depth={})",
                mstats.peak_pipeline_depth
            );

            // 4. Multi-user 4-lane concurrent MTP-3 batch (mixed seeds 42 & 1337) == single-user K=0!
            let multi_seeded_jobs: Vec<(Vec<i32>, GenParams, Option<usize>)> = (0..4)
                .map(|j| {
                    let pidx = j % test_prompts.len();
                    let sidx = j % seeds.len();
                    (test_prompts[pidx].1.clone(), seeded_params(gen_steps, seeds[sidx]), None)
                })
                .collect();
            let (rms_mtp, _, msstats) = run_scheduled_jobs(&mut cluster, cfg_mtp, multi_seeded_jobs)?;
            for j in 0..4 {
                let pidx = j % test_prompts.len();
                let sidx = j % seeds.len();
                let rep = rms_mtp[j].as_ref().map_err(|e| format!("multi-MTP seeded user {j}: {e}"))?;
                let want = &k0_seeded_all[pidx][sidx];
                if rep.generated_tokens != *want {
                    return Err(format!(
                        "multi-user MTP-3 seeded({}) user {j} diverged from single-user K=0!\n  got:  {:?}\n  want: {:?}",
                        seeds[sidx], rep.generated_tokens, want
                    ));
                }
            }
            println!(
                "  [MULTI-USER MTP-3 SEEDED] 4/4 concurrent users ({gen_steps} tok, seeds {seeds:?}) 100% EXACT vs single-user K=0 (peak_depth={})",
                msstats.peak_pipeline_depth
            );

            // 5. Small prompts one behind the other beside two writers whose verify steps are as
            //    wide as the lookup allows: their steps run inside tiles of a few rows, again and
            //    again on the same two lanes, one of them after a cancelled request.
            let (short, long_new, short_new) = (&test_prompts[0].1, 96usize, 4usize);
            let repeat = &test_prompts[test_prompts.len() - 1].1;
            let other = &test_prompts[1 % test_prompts.len()].1;
            for (round, seed) in [None, None, Some(42u64)].into_iter().enumerate() {
                let params = |n: usize| seed.map_or_else(|| greedy_params(n), |s| seeded_params(n, s));
                let mut alone = |prompt: &Vec<i32>, n: usize| -> Result<Vec<i32>, String> {
                    let (reps, _, _) = run_scheduled_jobs(&mut cluster, cfg_k0, vec![(prompt.clone(), params(n), None)])?;
                    reps[0].as_ref().map(|r| r.generated_tokens.clone()).map_err(|e| format!("overlap K=0: {e}"))
                };
                let want_long = [alone(short, long_new)?, alone(repeat, long_new)?];
                let (want_short, want_other) = (alone(short, short_new)?, alone(other, gen_steps)?);

                let mut jobs = vec![
                    (short.clone(), params(long_new), None),
                    (repeat.clone(), params(long_new), None),
                    (other.clone(), params(gen_steps), Some(4)),
                ];
                jobs.extend((0..12).map(|_| (short.clone(), params(short_new), None)));
                let users = jobs.len();
                let (reps, streamed, stats) = run_scheduled_jobs(&mut cluster, cfg_mtp, jobs)?;
                for user in 0..users {
                    let (want, got) = if user == 2 {
                        let n = streamed[user].len().min(want_other.len());
                        if n < 4 {
                            return Err(format!("overlap round {round}: the cancelled user got {n} tokens"));
                        }
                        (&want_other[..n], &streamed[user][..])
                    } else {
                        let rep = reps[user].as_ref().map_err(|e| format!("overlap round {round} user {user}: {e}"))?;
                        let want = want_long.get(user).unwrap_or(&want_short);
                        (&want[..], &rep.generated_tokens[..])
                    };
                    if got != want {
                        return Err(format!(
                            "overlap round {round} (seed {seed:?}) user {user}: {} tokens, alone {}\n  got:  {got:?}\n  want: {want:?}",
                            got.len(), want.len()
                        ));
                    }
                }
                println!(
                    "  [SMALL TILES BESIDE WRITERS round {round} seed {seed:?}] {users}/{users} users EXACT vs K=0 alone (writers {long_new} tok, 12 prompts of {} tok, user 2 cancelled at {} tok, tiles={} peak_depth={})",
                    short.len(), streamed[2].len(), stats.total_tiles, stats.peak_pipeline_depth
                );
            }
        }

        Ok(())
    })();

    let close_res = cluster.close_all();

    match (run_res, close_res) {
        (Ok(()), Ok(())) => {
            println!("\nPASS nemochonk pipeline-check across {world_size} card(s), all cards released cleanly.");
            Ok(())
        }
        (Err(e), Ok(())) => Err(e),
        (Ok(()), Err(c)) => Err(format!("cluster close error: {c}")),
        (Err(e), Err(c)) => Err(format!("{e} (close: {c})")),
    }
}

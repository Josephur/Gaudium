//! The check itself: starts a worker for each card, feeds the prompts and compares with the reference.

use super::compare::{compare_f32, top_k_ids};
use super::forward::{run_forward, run_reset};
use super::*;

/// Coordinator entry point:
/// `--nemochonk-ref-check --model <dir> --kernels <dir> --h6 <path> --ref <dir> [--ref <dir> ...]
///   [--cards PCI,...] [--max-ctx N] [--lanes N] [--gen N] [--dump-blocks] [--test-mtp] [--verify-transport]`
pub fn run_ref_check(args: &[String]) -> Result<(), String> {
    let tiles = PrefillOptions::from_env()?.tiles;
    let mut model_dir: Option<PathBuf> = None;
    let mut kernels_dir: Option<PathBuf> = None;
    let mut h6_path: Option<PathBuf> = None;
    let mut ref_dirs: Vec<PathBuf> = Vec::new();
    let mut cards_arg: Option<String> = None;
    let mut max_ctx: u64 = 131_072;
    let mut lanes: usize = 1;
    let mut gen_steps: usize = 8;
    let tile_policy = resolve_prefill_tile_policy()?;
    let mut border_rows: u32 = match tile_policy {
        crate::engine::nemochonk::runtime::engine::PrefillTilePolicy::Fixed(n) => n,
        crate::engine::nemochonk::runtime::engine::PrefillTilePolicy::Auto => 2_048,
    };
    let mut bf16_kv: bool = true;
    let mut bench_prefill_lens: Vec<usize> = Vec::new();
    let mut dump_blocks = false;
    let mut test_mtp = false;
    let mut include_mtp = true;
    let mut verify_transport = false;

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
                max_ctx = args
                    .get(i)
                    .ok_or("--max-ctx needs int")?
                    .parse()
                    .map_err(|_| "invalid --max-ctx")?;
            }
            "--lanes" => {
                i += 1;
                lanes = args
                    .get(i)
                    .ok_or("--lanes needs int")?
                    .parse()
                    .map_err(|_| "invalid --lanes")?;
            }
            "--gen" => {
                i += 1;
                gen_steps = args
                    .get(i)
                    .ok_or("--gen needs int")?
                    .parse()
                    .map_err(|_| "invalid --gen")?;
            }
            "--tile-rows" => {
                i += 1;
                border_rows = args
                    .get(i)
                    .ok_or("--tile-rows needs int")?
                    .parse()
                    .map_err(|_| "invalid --tile-rows")?;
                tiles.check_rows(border_rows).map_err(|e| format!("--tile-rows: {e}"))?;
            }
            "--bench-prefill" => {
                i += 1;
                let csv = args.get(i).ok_or("--bench-prefill needs comma-separated lengths")?;
                for part in csv.split(',').filter(|s| !s.is_empty()) {
                    let len: usize = part
                        .trim()
                        .parse()
                        .map_err(|_| format!("invalid --bench-prefill length '{part}'"))?;
                    if len == 0 {
                        return Err("--bench-prefill length must be > 0".into());
                    }
                    bench_prefill_lens.push(len);
                }
            }
            "--bf16-kv" => bf16_kv = true,
            "--fp8-kv" => bf16_kv = false,
            "--dump-blocks" => dump_blocks = true,
            "--test-mtp" => test_mtp = true,
            "--no-mtp" => include_mtp = false,
            "--verify-transport" => verify_transport = true,
            other => return Err(format!("unknown {REF_CHECK_FLAG} argument '{other}'")),
        }
        i += 1;
    }

    let prefill_buckets = prefill_buckets_from_env()?;
    let model_dir = model_dir.ok_or("pass --model <dir>")?;
    let kernels_dir = kernels_dir.ok_or("pass --kernels <dir>")?;
    let h6_path = h6_path.ok_or("pass --h6 <path>")?;
    let h6_bytes = direct_load::load_h6(&h6_path).map_err(|e| e.to_string())?;
    let _ = Coefficients::verify(H6_VERSION, &h6_bytes)
        .map_err(|e| format!("verify H6 {}: {e}", h6_path.display()))?;
    if ref_dirs.is_empty() && bench_prefill_lens.is_empty() {
        return Err("pass at least one --ref <nemo-ref-prompt-dir> or --bench-prefill <csv>".into());
    }
    let raw_pcis = match cards_arg {
        Some(s) => s,
        None => std::env::var("IG_PCI")
            .map_err(|_| "pass --cards PCI0,... or run inside an ig-nemo job with IG_PCI set".to_string())?
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(","),
    };
    let requested = parse_pci_list(&raw_pcis)?;
    let resolved = resolve_pci_cards(&requested)?;
    let n = resolved.len();

    let mut dram_min = u64::MAX;
    let mut budgets = Vec::with_capacity(n);
    for info in &resolved {
        let total = info
            .probe_hw()
            .map(|p| p.dram_size_bytes)
            .filter(|&b| b > 0)
            .ok_or_else(|| format!("HBM probe failed on {}", info.pci))?;
        dram_min = dram_min.min(total);
        budgets.push(CardBudget::from_dram_bytes(info.pci.clone(), total, false));
    }

    let spec = NemoChonkSpec::from_dir(&model_dir).map_err(|e| e.to_string())?;
    let formats = StageFormats::from_env(&spec)?;
    let prompt_options = PrefillOptions::for_load(n, lanes, border_rows, &formats)?;
    let (mask_tail, rest_rows) = (prompt_options.mask_tail, prompt_options.tiles.rest_rows(border_rows));
    let spec = spec.with_scan(&formats, true)?;
    let mut state_opts = spec.default_state_opts(max_ctx, lanes as u64);
    state_opts.kv_format = if bf16_kv {
        KvCacheFormat::Bf16
    } else {
        KvCacheFormat::Fp8Group128F32Scale
    };
    let req = PlacementRequest::from_spec_with_formats(
        &spec,
        SpecPlacementOpts {
            state: state_opts,
            max_step_rows: 16,
            tile_rows: border_rows,
            prefix_slots: 0,
            include_vision: false,
            include_mtp,
            kernel_code_bytes_per_card: 16 << 20,
            border_buffers: 2,
        },
        budgets,
        &formats,
    )?;
    let placement = compact::place(&spec, &req, state_opts, &formats, None)?;
    let slot_bytes = (placement.border_token_bytes as usize * border_rows as usize)
        .max(1 << 20)
        .next_multiple_of(4096);
    let all_pcis_csv = resolved
        .iter()
        .map(|c| c.pci.canonical())
        .collect::<Vec<_>>()
        .join(",");

    let mut rings = Vec::with_capacity(n.saturating_sub(1));
    let mut ring_fds = Vec::with_capacity(n.saturating_sub(1));
    for hop in 0..n.saturating_sub(1) {
        let (ring, fd) =
            ShmRingMapping::create_memfd(&format!("nc_ref_hop_{hop}"), 2, slot_bytes)?;
        rings.push(ring);
        ring_fds.push(fd);
    }

    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let sock_dir = std::env::temp_dir().join(format!("nc-ref-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&sock_dir);
    std::fs::create_dir_all(&sock_dir).map_err(|e| e.to_string())?;

    let mut listeners = Vec::with_capacity(n);
    let mut children = Vec::with_capacity(n);
    for (rank, info) in resolved.iter().enumerate() {
        let spath = sock_dir.join(format!("w{rank}.sock"));
        let listener = UnixListener::bind(&spath).map_err(|e| e.to_string())?;
        let child = spawn_scoped_card_process(
            &exe,
            REF_WORKER_FLAG,
            &spath,
            info,
            rank,
            n,
            "nemochonk-ref",
        )?;
        let child = crate::engine::direct_left::started(child, std::os::fd::AsFd::as_fd(&listener));
        listeners.push(listener);
        children.push(child);
    }

    let mut socks = Vec::with_capacity(n);
    let mut setup_err: Option<String> = None;
    for (rank, listener) in listeners.into_iter().enumerate() {
        match listener.accept() {
            Ok((mut sock, _)) => {
                crate::engine::direct_left::connected(&mut children[rank], std::os::fd::AsFd::as_fd(&sock));
                let _ = sock.set_read_timeout(Some(Duration::from_secs(600)));
                let _ = sock.set_write_timeout(Some(Duration::from_secs(600)));
                let has_rx = rank > 0;
                let has_tx = rank + 1 < n;
                let res = (|| -> Result<(), String> {
                    w_u64(&mut sock, rank as u64)?;
                    w_u64(&mut sock, n as u64)?;
                    w_str(&mut sock, &resolved[rank].pci.canonical())?;
                    w_str(&mut sock, &model_dir.to_string_lossy())?;
                    w_str(&mut sock, &kernels_dir.to_string_lossy())?;
                    w_bytes(&mut sock, &h6_bytes)?;
                    w_u64(&mut sock, max_ctx)?;
                    w_u64(&mut sock, lanes as u64)?;
                    w_u64(&mut sock, u64::from(include_mtp))?;
                    w_u64(&mut sock, u64::from(verify_transport))?;
                    w_u64(&mut sock, u64::from(border_rows))?;
                    w_u64(&mut sock, u64::from(bf16_kv))?;
                    w_u64(&mut sock, slot_bytes as u64)?;
                    w_u64(&mut sock, dram_min)?;
                    w_str(&mut sock, &all_pcis_csv)?;
                    w_u64(&mut sock, u64::from(has_rx))?;
                    w_u64(&mut sock, u64::from(has_tx))?;
                    if has_rx {
                        fd_pass::send_fd(&sock, ring_fds[rank - 1].as_raw_fd())
                            .map_err(|e| format!("send rx fd: {e}"))?;
                    }
                    if has_tx {
                        fd_pass::send_fd(&sock, ring_fds[rank].as_raw_fd())
                            .map_err(|e| format!("send tx fd: {e}"))?;
                    }
                    Ok(())
                })();
                socks.push(sock);
                if let Err(e) = res {
                    setup_err = Some(e);
                    break;
                }
            }
            Err(e) => {
                setup_err = Some(format!("accept rank {rank}: {e}"));
                break;
            }
        }
    }

    // Wait for all N workers to load weights and stage kernels.
    let load_t0 = Instant::now();
    if setup_err.is_none() {
        let reps: Vec<Result<(usize, usize, u64, u64, f64), String>> = crate::threads::scope(|sc| {
            let mut joins = Vec::with_capacity(socks.len());
            for (rank, sock) in socks.iter_mut().enumerate() {
                joins.push(sc.spawn(move || match r_u64(sock) {
                    Ok(RC_OK) => Ok((
                        r_u64(sock)? as usize,
                        r_u64(sock)? as usize,
                        r_u64(sock)?,
                        r_u64(sock)?,
                        r_f64(sock)?,
                    )),
                    Ok(RC_ERR) => Err(format!("stage {rank} open failed: {}", r_str(sock).unwrap_or_default())),
                    other => Err(format!("stage {rank} unexpected open reply: {other:?}")),
                }));
            }
            joins
                .into_iter()
                .map(|j| crate::threads::wait(j).unwrap_or_else(|_| Err("open wait panicked".into())))
                .collect()
        })?;
        for (rank, r) in reps.into_iter().enumerate() {
            match r {
                Ok((bs, be, up, arena_b, secs)) => {
                    println!(
                        "  READY stage {rank} [{}]: blocks {bs}..{be} | weights {:.2} GiB | arena {:.2} GiB | {:.2} s",
                        resolved[rank].pci,
                        up as f64 / (1u64 << 30) as f64,
                        arena_b as f64 / (1u64 << 30) as f64,
                        secs,
                    );
                }
                Err(e) => {
                    setup_err.get_or_insert(e);
                }
            }
        }
    }
    println!("All {n} stage(s) ready in {:.2} s", load_t0.elapsed().as_secs_f64());

    let mut step_seq = 0u64;

    let run_res: Result<(), String> = if let Some(err) = setup_err {
        Err(err)
    } else {
        let mut overall = Ok(());
        for ref_dir in &ref_dirs {
            let prompt_name = ref_dir
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| ref_dir.display().to_string());
            let r = (|| -> Result<(), String> {
                let (prompt_tokens, ref_greedy) = read_meta_prompt_tokens(ref_dir)?;
                let t_pre = prompt_tokens.len();
                println!("\n=== Ref check: {prompt_name} (prompt_len={t_pre}, cards={n}) ===");
                run_reset(&mut socks, 0)?;

                // 1. Prefill (chunked by border_rows if prompt_len > border_rows).
                let mut prefill_h_all = Vec::<u16>::new();
                let mut prefill_logits = Vec::<f32>::new();
                let mut prefill_argmax = Vec::<i32>::new();
                let mut prefill_blocks: BTreeMap<usize, Vec<u16>> = BTreeMap::new();
                let mut pos = 0usize;
                let pre_t0 = Instant::now();
                while pos < t_pre {
                    let chunk = (t_pre - pos).min(border_rows as usize);
                    step_seq += 1;
                    let is_last_chunk = pos + chunk == t_pre;
                    let need_all = test_mtp || (t_pre <= border_rows as usize);
                    let (toks, logits, h, bmap, us) = run_forward(
                        &mut socks,
                        &rings,
                        step_seq,
                        0,
                        pos as u64,
                        chunk as u32,
                        &prompt_tokens[pos..pos + chunk],
                        need_all,
                        is_last_chunk && !need_all,
                        dump_blocks,
                    )?;
                    if need_all {
                        prefill_h_all.extend_from_slice(&h);
                        prefill_logits = logits;
                        prefill_argmax = toks;
                    } else if is_last_chunk {
                        prefill_h_all = h;
                        prefill_logits = logits;
                        prefill_argmax = toks;
                    }
                    for (bidx, vals) in bmap {
                        prefill_blocks.entry(bidx).or_default().extend_from_slice(&vals);
                    }
                    let _ = us;
                    pos += chunk;
                }
                let pre_ms = pre_t0.elapsed().as_secs_f64() * 1e3;

                // Optional per-block streams_out check vs N1 32-bit reference (must match >= 1 block if requested).
                let mut comparisons_checked = 0usize;
                if dump_blocks {
                    let mut blocks_checked = 0usize;
                    for (bidx, got_u16) in &prefill_blocks {
                        let p = ref_dir.join(format!("prefill_block_{bidx:02}_streams_out.npy"));
                        if p.is_file() {
                            let want = read_npy_f32(&p)?;
                            let got_f32: Vec<f32> = got_u16.iter().map(|&u| bf16_to_f32(u)).collect();
                            let st = compare_f32(&got_f32, &want.data)?;
                            println!(
                                "  block {bidx:02} streams_out: cos={:.6} rel_l2={:.5} max_abs={:.4} nans={}",
                                st.cos, st.rel_l2, st.max_abs, st.nans
                            );
                            if st.nans > 0 {
                                return Err(format!("{prompt_name} block {bidx:02} had {} NaNs", st.nans));
                            }
                            blocks_checked += 1;
                            comparisons_checked += 1;
                        }
                    }
                    if blocks_checked == 0 {
                        return Err(format!(
                            "{prompt_name} --dump-blocks checked 0 reference files in {}",
                            ref_dir.display()
                        ));
                    }
                }

                // Compare prefill final logits (last row) vs prefill_last_logits.npy (mandatory).
                let vocab = spec.vocab_size as usize;
                let last_row_logits = &prefill_logits[prefill_logits.len() - vocab..];
                let got_tok0 = *prefill_argmax.last().ok_or("missing prefill argmax")?;
                let ref_pre_path = if ref_dir.join("prefill_last_logits.npy").is_file() {
                    ref_dir.join("prefill_last_logits.npy")
                } else {
                    ref_dir.join("prefill_logits.npy")
                };
                if !ref_pre_path.is_file() {
                    return Err(format!(
                        "{prompt_name}: missing prefill_last_logits.npy in {} (refusing unchecked prefill)",
                        ref_dir.display()
                    ));
                }
                {
                    let ref_l = read_npy_f32(&ref_pre_path)?;
                    let want_last = &ref_l.data[ref_l.data.len() - vocab..];
                    let st = compare_f32(last_row_logits, want_last)?;
                    let want_top5 = top_k_ids(want_last, 5);
                    let got_top5 = top_k_ids(last_row_logits, 5);
                    let top1_ok = got_top5[0].0 == want_top5[0].0;
                    println!(
                        "  [PREFILL] {:.1} ms | logits cos={:.6} rel_l2={:.5} max_abs={:.4} nans={} | top1 got={} want={} ({}) | got_top3={:?} want_top3={:?}",
                        pre_ms,
                        st.cos,
                        st.rel_l2,
                        st.max_abs,
                        st.nans,
                        got_top5[0].0,
                        want_top5[0].0,
                        if top1_ok { "EXACT" } else { "DIFF" },
                        &got_top5[..3],
                        &want_top5[..3],
                    );
                    comparisons_checked += 1;
                    if st.nans > 0 || st.cos < 0.99 {
                        return Err(format!(
                            "{prompt_name} prefill logits failed: cos={:.6} nans={}",
                            st.cos, st.nans
                        ));
                    }
                }

                // 2. Built-in 3-deep MTP check against N1's mtp_d{0,1,2}_logits.npy (mandatory when --test-mtp).
                if test_mtp && include_mtp && spec.mtp.is_some() {
                    let last_sock = socks.last_mut().unwrap();
                    let dim = spec.dim as usize;
                    // Prime MTP on prompt prefix `0..t_pre-1` paired with shifted tokens `prompt_tokens[1..]`.
                    if t_pre > 1 && prefill_h_all.len() >= t_pre * dim {
                        let n_prime = t_pre - 1;
                        w_u64(last_sock, RC_OP_MTP)?;
                        w_u64(last_sock, 0)?; // lane 0
                        w_u64(last_sock, 0)?; // mtp_pos = 0
                        w_u64(last_sock, 0)?; // compute_logits = false
                        w_i32_vec(last_sock, &prompt_tokens[1..])?;
                        w_u16_vec(last_sock, &prefill_h_all[..n_prime * dim])?;
                        match r_u64(last_sock)? {
                            RC_OK => {
                                let _ = r_u16_vec(last_sock)?;
                                let _ = r_i32_vec(last_sock)?;
                                let _ = r_f32_vec(last_sock)?;
                            }
                            RC_ERR => return Err(format!("MTP prime failed: {}", r_str(last_sock)?)),
                            other => return Err(format!("unexpected MTP prime reply {other}")),
                        }
                    }
                    let depth = spec.mtp.as_ref().unwrap().depth as usize;
                    let mut cur_tok = got_tok0;
                    let mut cur_h = prefill_h_all[prefill_h_all.len() - dim..].to_vec();
                    let mut mtp_preds = Vec::with_capacity(depth);
                    let mut mtp_checked = 0usize;
                    for d_idx in 0..depth {
                        let mtp_pos = (t_pre.saturating_sub(1) + d_idx) as u64;
                        w_u64(last_sock, RC_OP_MTP)?;
                        w_u64(last_sock, 0)?;
                        w_u64(last_sock, mtp_pos)?;
                        w_u64(last_sock, 1)?; // compute_logits = true
                        w_i32_vec(last_sock, &[cur_tok])?;
                        w_u16_vec(last_sock, &cur_h)?;
                        match r_u64(last_sock)? {
                            RC_OK => {
                                let next_h = r_u16_vec(last_sock)?;
                                let argmax = r_i32_vec(last_sock)?;
                                let logits = r_f32_vec(last_sock)?;
                                let pred = argmax[0];
                                mtp_preds.push(pred);
                                let ref_mtp_p = if ref_dir.join(format!("mtp_d{d_idx}_logits.npy")).is_file() {
                                    ref_dir.join(format!("mtp_d{d_idx}_logits.npy"))
                                } else {
                                    ref_dir.join(format!("mtp_depth_{d_idx}_logits.npy"))
                                };
                                if !ref_mtp_p.is_file() {
                                    return Err(format!(
                                        "{prompt_name}: missing mtp_d{d_idx}_logits.npy in {} (refusing unchecked MTP)",
                                        ref_dir.display()
                                    ));
                                }
                                let want_l = read_npy_f32(&ref_mtp_p)?;
                                let st = compare_f32(&logits, &want_l.data)?;
                                let wtop = top_k_ids(&want_l.data, 1)[0].0;
                                println!(
                                    "  [MTP depth {d_idx}] cos={:.6} max_abs={:.4} nans={} | pred got={pred} want={wtop} ({})",
                                    st.cos,
                                    st.max_abs,
                                    st.nans,
                                    if pred == wtop { "EXACT" } else { "DIFF" }
                                );
                                mtp_checked += 1;
                                comparisons_checked += 1;
                                if st.nans > 0 || st.cos < 0.99 || pred != wtop {
                                    return Err(format!(
                                        "{prompt_name} MTP depth {d_idx} mismatch: cos={:.6} nans={} got={pred} want={wtop}",
                                        st.cos, st.nans
                                    ));
                                }
                                cur_tok = pred;
                                cur_h = next_h;
                            }
                            RC_ERR => return Err(format!("MTP depth {d_idx} failed: {}", r_str(last_sock)?)),
                            other => return Err(format!("unexpected MTP reply {other}")),
                        }
                    }
                    if mtp_checked != depth {
                        return Err(format!(
                            "{prompt_name}: checked {mtp_checked}/{depth} MTP depths"
                        ));
                    }
                    println!("  [MTP summary] depth-{depth} draft tokens: {mtp_preds:?} ({mtp_checked}/{depth} EXACT)");
                }

                // 3. Greedy decode steps (`decode_00`, `decode_01`, ..., up to `gen_steps`).
                let mut generated = vec![got_tok0];
                let mut cur_tok = got_tok0;
                let mut dec_times_ms = Vec::new();
                let mut dec_stage_us: Vec<Vec<f64>> = Vec::new();
                let mut decode_logits_checked = 0usize;
                for step in 0..gen_steps.saturating_sub(1) {
                    if cur_tok == 2 {
                        // Match N1's nemochonk_ref.rs EOS stop (</s> = 2).
                        break;
                    }
                    step_seq += 1;
                    let dec_pos = (t_pre + step) as u64;
                    let dt0 = Instant::now();
                    let (toks, logits, _, _, stage_us) = run_forward(
                        &mut socks,
                        &rings,
                        step_seq,
                        0,
                        dec_pos,
                        1,
                        &[cur_tok],
                        true,
                        false,
                        false,
                    )?;
                    let d_ms = dt0.elapsed().as_secs_f64() * 1e3;
                    dec_times_ms.push(d_ms);
                    dec_stage_us.push(stage_us);
                    let next_tok = toks[0];
                    generated.push(next_tok);

                    let ref_dec_p = ref_dir.join(format!("decode_{step:02}_logits.npy"));
                    if ref_dec_p.is_file() {
                        let ref_l = read_npy_f32(&ref_dec_p)?;
                        let st = compare_f32(&logits, &ref_l.data)?;
                        let wtop = top_k_ids(&ref_l.data, 1)[0].0;
                        println!(
                            "  [DECODE {step:02}] {d_ms:.2} ms | logits cos={:.6} max_abs={:.4} nans={} | top1 got={next_tok} want={wtop} ({})",
                            st.cos,
                            st.max_abs,
                            st.nans,
                            if next_tok == wtop { "EXACT" } else { "DIFF" },
                        );
                        decode_logits_checked += 1;
                        comparisons_checked += 1;
                        if st.nans > 0 || st.cos < 0.99 {
                            return Err(format!(
                                "{prompt_name} decode_{step:02} logits failed: cos={:.6} nans={}",
                                st.cos, st.nans
                            ));
                        }
                    }
                    cur_tok = next_tok;
                }
                if gen_steps > 1 && !dec_times_ms.is_empty() && decode_logits_checked == 0 {
                    return Err(format!(
                        "{prompt_name}: checked 0 decode_XX_logits.npy files in {}",
                        ref_dir.display()
                    ));
                }

                let med_ms = if dec_times_ms.is_empty() {
                    0.0
                } else {
                    let mut s = dec_times_ms.clone();
                    s.sort_by(|a, b| a.total_cmp(b));
                    s[s.len() / 2]
                };
                let ref_prefix = &ref_greedy[..ref_greedy.len().min(generated.len())];
                if ref_prefix.is_empty() {
                    return Err(format!(
                        "{prompt_name}: empty reference token comparison (got={}, ref={})",
                        generated.len(),
                        ref_greedy.len()
                    ));
                }
                let exact_match_len = generated
                    .iter()
                    .zip(ref_prefix)
                    .take_while(|(a, b)| a == b)
                    .count();
                comparisons_checked += ref_prefix.len();
                println!(
                    "  [GEN] got={generated:?}\n        ref={ref_prefix:?}\n        prefix_match={exact_match_len}/{} | median_decode={med_ms:.2} ms ({:.2} tok/s)",
                    ref_prefix.len(),
                    if med_ms > 0.0 { 1000.0 / med_ms } else { 0.0 }
                );
                if exact_match_len != ref_prefix.len() {
                    return Err(format!(
                        "{prompt_name}: generated token mismatch ({exact_match_len}/{} matched: got={generated:?}, ref={ref_prefix:?})",
                        ref_prefix.len()
                    ));
                }
                if comparisons_checked == 0 {
                    return Err(format!("{prompt_name}: 0 reference comparisons executed"));
                }
                let _ = read_npy_i32;
                Ok(())
            })();
            if let Err(e) = r {
                overall = Err(e);
                break;
            }
        }
        if overall.is_ok() && !bench_prefill_lens.is_empty() {
            let vocab_lim = (spec.vocab_size as usize).saturating_sub(16).max(1024);
            for &plen in &bench_prefill_lens {
                let r = (|| -> Result<(), String> {
                    if plen as u64 >= max_ctx {
                        return Err(format!(
                            "--bench-prefill len {plen} >= --max-ctx {max_ctx}"
                        ));
                    }
                    println!(
                        "\n=== Prefill benchmark: len={plen} tile_rows={border_rows} cards={n} max_ctx={max_ctx} ==="
                    );
                    run_reset(&mut socks, 0)?;
                    let prompt_tokens: Vec<i32> = (0..plen)
                        .map(|t| (1 + ((t.wrapping_mul(1_103_515_245).wrapping_add(12_345)) % vocab_lim)) as i32)
                        .collect();
                    let mut pos = 0usize;
                    let mut stage_sum_us = vec![0.0f64; n];
                    let mut last_tok = 0i32;
                    let t0 = Instant::now();
                    while pos < plen {
                        let (chunk, _) =
                            crate::engine::nemochonk::runtime::scheduler::plan_prompt_tile(
                                pos,
                                plen,
                                border_rows as usize,
                                false,
                                prefill_buckets,
                                mask_tail,
                                rest_rows,
                            );
                        let is_last = pos + chunk == plen;
                        step_seq += 1;
                        let (toks, logits, _, _, us) = run_forward(
                            &mut socks,
                            &rings,
                            step_seq,
                            0,
                            pos as u64,
                            chunk as u32,
                            &prompt_tokens[pos..pos + chunk],
                            false,
                            is_last,
                            false,
                        )?;
                        for (s, u) in stage_sum_us.iter_mut().zip(us.iter()) {
                            *s += *u;
                        }
                        if is_last {
                            let nans = logits.iter().filter(|v| !v.is_finite()).count();
                            if nans > 0 {
                                return Err(format!("bench-prefill len={plen} produced {nans} non-finite logits"));
                            }
                            last_tok = toks.last().copied().unwrap_or(-1);
                        }
                        pos += chunk;
                    }
                    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
                    let tok_s = (plen as f64) / (wall_ms * 1e-3);
                    let sum_ms: Vec<String> =
                        stage_sum_us.iter().map(|u| format!("{:.1}", u / 1e3)).collect();
                    println!(
                        "  [BENCH PREFILL] len={plen:6} tile={border_rows:4} | TTFT={wall_ms:9.2} ms ({tok_s:7.2} tok/s) | stages_ms=[{}] | next_tok={last_tok} (0 NaNs)",
                        sum_ms.join(", "),
                    );
                    Ok(())
                })();
                if let Err(e) = r {
                    overall = Err(e);
                    break;
                }
            }
        }
        overall
    };

    // Always abort rings, close every worker cleanly, and wait for every PID.
    for r in &rings {
        r.abort();
    }
    for s in &mut socks {
        let _ = w_u64(s, RC_OP_CLOSE);
        let _ = r_u64(s);
        let _ = s.shutdown(std::net::Shutdown::Both);
    }
    let mut close_errs = Vec::new();
    for (rank, mut child) in children.into_iter().enumerate() {
        if let Err(e) = crate::engine::direct_left::wait(&mut child, Instant::now()) {
            close_errs.push(format!("stage {rank} [{}]: {e}", resolved[rank].pci));
        }
    }
    let _ = std::fs::remove_dir_all(&sock_dir);

    match (run_res, close_errs.is_empty()) {
        (Ok(()), true) => {
            println!("\nPASS nemochonk ref-check across {n} card(s), all cards released cleanly.");
            Ok(())
        }
        (Err(e), true) => Err(e),
        (Ok(()), false) => Err(format!("teardown error(s): {}", close_errs.join("; "))),
        (Err(e), false) => Err(format!("{e} (teardown: {})", close_errs.join("; "))),
    }
}

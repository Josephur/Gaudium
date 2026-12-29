//! The check of the load on several cards (`--nemochonk-load-check`): the parent's side.
use super::*;

/// Coordinator entry point (`--nemochonk-load-check --model <dir> [--cards PCI,...] [--max-ctx N] [--lanes N] [--no-mtp] [--verify-transport]`).
pub fn run_load_check(args: &[String]) -> Result<(), String> {
    let mut model_dir: Option<PathBuf> = None;
    let mut cards_arg: Option<String> = None;
    let mut max_ctx: u64 = 1_048_576;
    let mut lanes: usize = 1;
    let mut include_mtp = true;
    let mut verify_transport = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model_dir = Some(PathBuf::from(
                    args.get(i).ok_or("--model requires a directory path")?,
                ));
            }
            "--cards" => {
                i += 1;
                cards_arg = Some(
                    args.get(i)
                        .ok_or("--cards requires a comma-separated PCI list")?
                        .clone(),
                );
            }
            "--max-ctx" => {
                i += 1;
                max_ctx = args
                    .get(i)
                    .ok_or("--max-ctx requires an integer")?
                    .parse::<u64>()
                    .map_err(|_| "invalid --max-ctx")?;
            }
            "--lanes" => {
                i += 1;
                lanes = args
                    .get(i)
                    .ok_or("--lanes requires an integer")?
                    .parse::<usize>()
                    .map_err(|_| "invalid --lanes")?;
            }
            "--no-mtp" => include_mtp = false,
            "--verify-transport" => verify_transport = true,
            other => return Err(format!("unknown {LOAD_CHECK_FLAG} argument '{other}'")),
        }
        i += 1;
    }
    let model_dir = model_dir.ok_or("pass --model <dir>")?;
    let raw_pcis = match cards_arg {
        Some(s) => s,
        None => std::env::var("IG_PCI")
            .map_err(|_| "pass --cards PCI0,... or run inside an ig-nemo job with IG_PCI set".to_string())?
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(","),
    };
    let requested: Vec<PciAddr> = parse_pci_list(&raw_pcis)?;
    let resolved = resolve_pci_cards(&requested)?;
    let n = resolved.len();

    // Probe real HBM on each card BEFORE spawning workers.
    let mut dram_min = u64::MAX;
    let mut budgets = Vec::with_capacity(n);
    for info in &resolved {
        let total = info
            .probe_hw()
            .map(|p| p.dram_size_bytes)
            .filter(|&b| b > 0)
            .ok_or_else(|| {
                format!(
                    "could not probe HBM size on card {} ({})",
                    info.pci,
                    info.control_node.display()
                )
            })?;
        let free = info.dram_usage().map(|u| u.free_bytes).unwrap_or(total);
        println!(
            "  card {}: pci={} module={:?} accel={} total={:.2} GiB free={:.2} GiB",
            budgets.len(),
            info.pci,
            info.module_id,
            info.accel_index,
            total as f64 / (1u64 << 30) as f64,
            free as f64 / (1u64 << 30) as f64
        );
        dram_min = dram_min.min(total);
        budgets.push(CardBudget::from_dram_bytes(info.pci.clone(), total, false));
    }

    let spec = NemoChonkSpec::from_dir(&model_dir).map_err(|e| e.to_string())?;
    let formats = StageFormats::from_env(&spec)?;
    check_lossless_kernels(&formats)?;
    drop(crate::engine::nemochonk::cards::lossless::prepare(
        &formats, &spec, &model_dir,
    )?);
    let state_opts = spec.default_state_opts(max_ctx, lanes as u64);
    let req = PlacementRequest::from_spec(
        &spec,
        SpecPlacementOpts {
            state: state_opts,
            max_step_rows: 16,
            tile_rows: 64,
            prefix_slots: 0,
            include_vision: false,
            include_mtp,
            kernel_code_bytes_per_card: 16 << 20,
            border_buffers: 2,
        },
        budgets,
    )?;
    let placement = plan_placement(&req)?;
    let border_rows = 64u32;
    let slot_bytes = (placement.border_token_bytes as usize * border_rows as usize)
        .max(1 << 20)
        .next_multiple_of(4096);
    let all_pcis_csv = resolved
        .iter()
        .map(|c| c.pci.canonical())
        .collect::<Vec<_>>()
        .join(",");

    println!(
        "=== NemoChonk Real Checkpoint Load Check ({} blocks, dim={}, {} card(s), ctx={}, lanes={}, mtp={}, verify_transport={}) ===",
        spec.num_blocks, spec.dim, n, max_ctx, lanes, include_mtp, verify_transport
    );
    for st in &placement.stages {
        let arena = StageArenaPlan::plan(
            &spec,
            &placement,
            st,
            state_opts,
            border_rows,
            if include_mtp { 2 } else { 1 },
            0,
        )?;
        println!(
            "  plan stage {} [{}]: blocks {}..{} | weights {:.2} GiB | state {:.2} GiB | scratch {:.2} GiB | arena {:.2} GiB",
            st.rank,
            st.pci,
            st.block_start,
            st.block_end,
            arena.weight_bytes as f64 / (1u64 << 30) as f64,
            arena.state_bytes as f64 / (1u64 << 30) as f64,
            arena.scratch_bytes as f64 / (1u64 << 30) as f64,
            arena.total_hbm_bytes as f64 / (1u64 << 30) as f64,
        );
    }

    // Create N-1 memfd rings when N > 1.
    let mut rings = Vec::with_capacity(n.saturating_sub(1));
    let mut ring_fds = Vec::with_capacity(n.saturating_sub(1));
    for hop in 0..n.saturating_sub(1) {
        let (ring, fd) =
            ShmRingMapping::create_memfd(&format!("nc_load_hop_{hop}"), 2, slot_bytes)?;
        rings.push(ring);
        ring_fds.push(fd);
    }

    let exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
    let sock_dir = std::env::temp_dir().join(format!("nc-load-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&sock_dir);
    std::fs::create_dir_all(&sock_dir)
        .map_err(|e| format!("mkdir {}: {e}", sock_dir.display()))?;

    let wall_t0 = Instant::now();
    let mut listeners = Vec::with_capacity(n);
    let mut children = Vec::with_capacity(n);
    for (rank, info) in resolved.iter().enumerate() {
        let spath = sock_dir.join(format!("w{rank}.sock"));
        let listener = UnixListener::bind(&spath)
            .map_err(|e| format!("bind {}: {e}", spath.display()))?;
        let child = spawn_scoped_card_process(
            &exe,
            LOAD_WORKER_FLAG,
            &spath,
            info,
            rank,
            n,
            "nemochonk-load",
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
                    w_u64(&mut sock, max_ctx)?;
                    w_u64(&mut sock, lanes as u64)?;
                    w_u64(&mut sock, u64::from(include_mtp))?;
                    w_u64(&mut sock, u64::from(verify_transport))?;
                    w_u64(&mut sock, u64::from(border_rows))?;
                    w_u64(&mut sock, slot_bytes as u64)?;
                    w_u64(&mut sock, dram_min)?;
                    w_str(&mut sock, &all_pcis_csv)?;
                    w_u64(&mut sock, u64::from(has_rx))?;
                    w_u64(&mut sock, u64::from(has_tx))?;
                    if has_rx {
                        fd_pass::send_fd(&sock, ring_fds[rank - 1].as_raw_fd())
                            .map_err(|e| format!("send rx memfd: {e}"))?;
                    }
                    if has_tx {
                        fd_pass::send_fd(&sock, ring_fds[rank].as_raw_fd())
                            .map_err(|e| format!("send tx memfd: {e}"))?;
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

    // Wait for ALL N cards to finish parallel streaming upload + HBM readback verification!
    let mut total_uploaded = 0u64;
    let mut total_arena = 0u64;
    if setup_err.is_none() {
        let load_replies: Vec<Result<(usize, usize, u64, u64, u64, u64, u64, f64), String>> =
            crate::threads::scope(|sc| {
                let mut joins = Vec::with_capacity(socks.len());
                for (rank, sock) in socks.iter_mut().enumerate() {
                    joins.push(sc.spawn(move || match r_u64(sock) {
                        Ok(LC_OK) => Ok((
                            r_u64(sock)? as usize,
                            r_u64(sock)? as usize,
                            r_u64(sock)?,
                            r_u64(sock)?,
                            r_u64(sock)?,
                            r_u64(sock)?,
                            r_u64(sock)?,
                            r_f64(sock)?,
                        )),
                        Ok(LC_ERR) => Err(format!(
                            "stage {rank} load failed: {}",
                            r_str(sock).unwrap_or_default()
                        )),
                        other => {
                            Err(format!("stage {rank} unexpected load reply: {other:?}"))
                        }
                    }));
                }
                joins
                    .into_iter()
                    .map(|j| crate::threads::wait(j).unwrap_or_else(|_| Err("load wait panicked".into())))
                    .collect()
            })?;

        for (rank, rep) in load_replies.into_iter().enumerate() {
            match rep {
                Ok((bs, be, up, st_b, arena_b, spots, digest, secs)) => {
                    total_uploaded += up;
                    total_arena += arena_b;
                    println!(
                        "  LOADED stage {rank} [{}]: blocks {bs}..{be} | weights {:.2} GiB | state {:.2} GiB | arena {:.2} GiB | {:.2} s ({:.2} GB/s) | {spots} HBM spot-checks OK (digest={digest:#018x})",
                        resolved[rank].pci,
                        up as f64 / (1u64 << 30) as f64,
                        st_b as f64 / (1u64 << 30) as f64,
                        arena_b as f64 / (1u64 << 30) as f64,
                        secs,
                        (up as f64 / 1e9) / secs.max(1e-6),
                    );
                }
                Err(e) => {
                    setup_err.get_or_insert(e);
                }
            }
        }
    }
    let wall_load_s = wall_t0.elapsed().as_secs_f64();

    // Run bit-exact border hop check across all loaded cards' REAL border RX/TX HBM spans!
    let run_res: Result<(), String> = if let Some(err) = setup_err {
        Err(err)
    } else {
        let hop_sizes = [
            placement.border_token_bytes,
            placement.border_token_bytes * 4,
            placement.border_token_bytes * u64::from(border_rows),
        ];
        let mut hop_err = Ok(());
        for (idx, &hbytes) in hop_sizes.iter().enumerate() {
            let seq = (idx + 1) as u64;
            let seed = 0x4e43_4c44_0000_0000u64 ^ hbytes ^ seq;
            let t0 = Instant::now();
            for s in &mut socks {
                w_u64(s, LC_HOP)?;
                w_u64(s, seq)?;
                w_u64(s, hbytes)?;
                w_u64(s, seed)?;
            }
            let reps: Vec<Result<f64, String>> = crate::threads::scope(|sc| {
                let mut joins = Vec::with_capacity(socks.len());
                for (rank, sock) in socks.iter_mut().enumerate() {
                    let rings_ref = &rings;
                    joins.push(sc.spawn(move || {
                        let res = match r_u64(sock) {
                            Ok(LC_OK) => r_f64(sock),
                            Ok(LC_ERR) => Err(format!(
                                "stage {rank} border hop failed: {}",
                                r_str(sock).unwrap_or_default()
                            )),
                            other => Err(format!("stage {rank} unexpected hop reply: {other:?}")),
                        };
                        if res.is_err() {
                            for r in rings_ref {
                                r.abort();
                            }
                        }
                        res
                    }));
                }
                joins
                    .into_iter()
                    .map(|j| crate::threads::wait(j).unwrap_or_else(|_| Err("hop wait panicked".into())))
                    .collect()
            })?;
            let chain_us = t0.elapsed().as_secs_f64() * 1e6;
            for rep in reps {
                if let Err(e) = rep {
                    hop_err = Err(e);
                    break;
                }
            }
            if hop_err.is_err() {
                break;
            }
            println!(
                "  BORDER HOP OK: {hbytes} B across {n} card(s) in {chain_us:.1} us (bit-exact verified, checksum={verify_transport})"
            );
        }
        hop_err
    };

    // Always abort rings, close all workers cleanly, and wait for every PID.
    for r in &rings {
        r.abort();
    }
    for s in &mut socks {
        let _ = w_u64(s, LC_CLOSE);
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
            println!(
                "PASS nemochonk load-check: {:.2} GiB weights ({:.2} GiB total HBM) loaded across {n} card(s) in {:.2} s ({:.2} GB/s agg), all HBM spot-checks & border hops bit-exact, all cards released cleanly.",
                total_uploaded as f64 / (1u64 << 30) as f64,
                total_arena as f64 / (1u64 << 30) as f64,
                wall_load_s,
                (total_uploaded as f64 / 1e9) / wall_load_s.max(1e-6),
            );
            Ok(())
        }
        (Err(e), true) => Err(e),
        (Ok(()), false) => Err(format!("teardown error(s): {}", close_errs.join("; "))),
        (Err(e), false) => Err(format!("{e} (teardown: {})", close_errs.join("; "))),
    }
}

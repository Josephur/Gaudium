//! The check of 1 to N cards against the CPU reference (`--nemochonk-ref-check`) and its card worker.

mod compare;
mod forward;
mod run;

use super::*;
pub(super) use compare::read_meta_prompt_tokens;
pub use run::run_ref_check;

/// Worker entry point (`--nemochonk-ref-worker <sock>`): opens one PCI card, loads its stage
/// weights, and executes real Direct-SCAL trunk + MTP steps over `HostMemoryTransport`.
pub fn serve_ref_worker(args: &[String]) -> Result<(), String> {
    // (it opens its card without a `Lease`)
    gaudium_base::before_a_card()?;
    let [sock_path] = args else {
        return Err(format!("usage: {REF_WORKER_FLAG} <unix-socket-path>"));
    };
    let mut sock = UnixStream::connect(sock_path)
        .map_err(|e| format!("connect ref-worker socket {sock_path}: {e}"))?;
    let _ = sock.set_read_timeout(Some(Duration::from_secs(600)));
    let _ = sock.set_write_timeout(Some(Duration::from_secs(600)));

    let rank = r_u64(&mut sock)? as usize;
    let world_size = r_u64(&mut sock)? as usize;
    let pci = r_str(&mut sock)?;
    let model_dir = PathBuf::from(r_str(&mut sock)?);
    let kernels_dir = PathBuf::from(r_str(&mut sock)?);
    let h6_bytes = r_bytes(&mut sock)?;
    let max_ctx = r_u64(&mut sock)?;
    let lanes = r_u64(&mut sock)? as usize;
    let include_mtp = r_u64(&mut sock)? != 0;
    let verify_transport = r_u64(&mut sock)? != 0;
    let border_rows = r_u64(&mut sock)? as u32;
    let bf16_kv = r_u64(&mut sock)? != 0;
    let slot_bytes = r_u64(&mut sock)? as usize;
    let card_dram_bytes = r_u64(&mut sock)?;
    let all_pcis_csv = r_str(&mut sock)?;
    let has_rx = r_u64(&mut sock)? != 0;
    let has_tx = r_u64(&mut sock)? != 0;

    let mut rx_rings = BTreeMap::new();
    let mut tx_rings = BTreeMap::new();
    if has_rx {
        let fd = fd_pass::recv_fd(&sock).map_err(|e| format!("recv rx memfd: {e}"))?;
        rx_rings.insert(
            CardRank(rank - 1),
            ShmRingMapping::attach_memfd(fd.as_raw_fd(), 2, slot_bytes)?,
        );
    }
    if has_tx {
        let fd = fd_pass::recv_fd(&sock).map_err(|e| format!("recv tx memfd: {e}"))?;
        tx_rings.insert(
            CardRank(rank + 1),
            ShmRingMapping::attach_memfd(fd.as_raw_fd(), 2, slot_bytes)?,
        );
    }

    let live = LiveReporter::for_active_device(&model_dir);
    live.set_phase(
        "loading",
        &format!("ref stage {rank}/{world_size} [{pci}]: planning & opening"),
    );

    let open_res = (|| -> Result<(DirectStageBackend, HostMemoryTransport<SharedCardMemoryIo>, StageUploadReport), String> {
        let spec = NemoChonkSpec::from_dir(&model_dir).map_err(|e| e.to_string())?;
        let formats = StageFormats::from_env(&spec)?;
        let spec = spec.with_scan(&formats, false)?;
        let pcis = parse_pci_list(&all_pcis_csv)?;
        let budgets: Vec<CardBudget> = pcis
            .into_iter()
            .map(|p| CardBudget::from_dram_bytes(p, card_dram_bytes, false))
            .collect();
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
        let placement: PlacementPlan = compact::place(&spec, &req, state_opts, &formats, None, 0)?;
        let stage = &placement.stages[rank];
        let arena = StageArenaPlan::plan(
            &spec,
            &placement,
            stage,
            state_opts,
            border_rows,
            if include_mtp { 2 } else { 1 },
            0,
        )?;
        let (backend, shared, report) =
            DirectStageBackend::open(spec, arena, &model_dir, &kernels_dir, &h6_bytes, None, live)?;
        backend.live.set_phase(
            "ready",
            &format!(
                "ref stage {rank}/{world_size} [{pci}] ready ({:.2} GiB weights)",
                report.uploaded_bytes as f64 / (1u64 << 30) as f64
            ),
        );
        let io = SharedCardMemoryIo::new(shared);
        let transport = HostMemoryTransport::new(
            CardRank(rank),
            world_size,
            Duration::from_secs(120),
            io,
            tx_rings,
            rx_rings,
        )
        .with_integrity_check(verify_transport);
        Ok((backend, transport, report))
    })();

    let (mut backend, mut transport, report) = match open_res {
        Ok(v) => v,
        Err(e) => {
            let _ = w_u64(&mut sock, RC_ERR);
            let _ = w_str(&mut sock, &e);
            return Err(e);
        }
    };

    w_u64(&mut sock, RC_OK)?;
    w_u64(&mut sock, backend.arena().block_start as u64)?;
    w_u64(&mut sock, backend.arena().block_end as u64)?;
    w_u64(&mut sock, report.uploaded_bytes)?;
    w_u64(&mut sock, backend.arena().total_hbm_bytes)?;
    w_f64(&mut sock, report.elapsed_secs)?;

    let mut run_err: Option<String> = None;
    loop {
        let op = match r_u64(&mut sock) {
            Ok(v) => v,
            Err(e) => {
                run_err = Some(format!("control socket closed: {e}"));
                break;
            }
        };
        if op == RC_OP_CLOSE {
            break;
        }
        match op {
            RC_OP_RESET => {
                let lane = r_u64(&mut sock)? as usize;
                match backend.reset_lane(lane) {
                    Ok(()) => w_u64(&mut sock, RC_OK)?,
                    Err(e) => {
                        let _ = w_u64(&mut sock, RC_ERR);
                        let _ = w_str(&mut sock, &e);
                        run_err = Some(e);
                        break;
                    }
                }
            }
            RC_OP_FORWARD => {
                let step_seq = r_u64(&mut sock)?;
                let lane = r_u64(&mut sock)? as usize;
                let start_pos = r_u64(&mut sock)?;
                let rows = r_u64(&mut sock)? as u32;
                let want_all_logits = r_u64(&mut sock)? != 0;
                let want_last_head = r_u64(&mut sock)? != 0;
                let dump_blocks = r_u64(&mut sock)? != 0;
                let input_tokens = r_i32_vec(&mut sock)?;

                let step_res = (|| -> Result<(LaneRowsOutput, f64), String> {
                    if backend.profile_enabled {
                        backend.reset_step_profile();
                    }
                    let expert_class = if want_last_head || rows > 1 || start_pos == 0 {
                        ExpertClass::Reading
                    } else {
                        ExpertClass::Writing
                    };
                    let rx_hop = if rank > 0 {
                        let rx = backend.border_span(rows, false, expert_class)?;
                        let tag = TransferTag {
                            step_seq,
                            lane_mask: 1u64 << lane.min(63),
                            stage_hop: (rank - 1) as u16,
                            kind: TransferKind::ForwardResidual,
                        };
                        Some(transport.recv(CardRank(rank - 1), rx, tag)?)
                    } else {
                        None
                    };
                    let t0 = Instant::now();
                    let probe_set: Option<BTreeSet<usize>> = if dump_blocks {
                        Some((backend.arena().block_start..backend.arena().block_end).collect())
                    } else {
                        None
                    };
                    let out = backend.exec_lane_rows(
                        lane,
                        start_pos,
                        rows,
                        &input_tokens,
                        0,
                        false,
                        want_all_logits,
                        want_last_head,
                        false,
                        expert_class,
                        probe_set.as_ref(),
                    )?;
                    let compute_us = t0.elapsed().as_secs_f64() * 1e6;
                    let tx_hop = if rank + 1 < world_size {
                        let tx = backend.border_span(rows, true, expert_class)?;
                        let tag = TransferTag {
                            step_seq,
                            lane_mask: 1u64 << lane.min(63),
                            stage_hop: rank as u16,
                            kind: TransferKind::ForwardResidual,
                        };
                        Some(transport.send(CardRank(rank + 1), tx, tag)?)
                    } else {
                        None
                    };
                    if backend.profile_enabled {
                        let p = backend.step_profile();
                        write_stage_stderr_line(&format!(
                            "[PROFILE ref stage {rank}] pos={start_pos} rows={rows} total={:.2}ms | prep={:.2}ms run={:.2}ms rel={:.2}ms up={:.2}ms dn={:.2}ms (dags={} edmas={}) | emb={:.2} gdp={:.2} sparse={:.2} dense={:.2} moe={:.2} head={:.2} | rx={:.1}us tx={:.1}us\n",
                            compute_us / 1e3,
                            p.prepare_us / 1e3, p.run_us / 1e3, p.release_us / 1e3,
                            p.upload_us / 1e3, p.download_us / 1e3, p.dag_count, p.edma_count,
                            p.embed_us / 1e3, p.gdp_us / 1e3, p.sparse_us / 1e3,
                            p.dense_us / 1e3, p.moe_us / 1e3, p.head_us / 1e3,
                            rx_hop.map_or(0.0, |h| h.elapsed_us),
                            tx_hop.map_or(0.0, |h| h.elapsed_us),
                        ));
                    }
                    Ok((out, compute_us))
                })();

                match step_res {
                    Ok((out, compute_us)) => {
                        w_u64(&mut sock, RC_OK)?;
                        w_f64(&mut sock, compute_us)?;
                        w_i32_vec(&mut sock, &out.argmax_tokens)?;
                        w_f32_vec(&mut sock, &out.logits_f32)?;
                        w_u16_vec(&mut sock, &out.last_hidden_bf16)?;
                        w_u64(&mut sock, out.block_streams_bf16.len() as u64)?;
                        for (bidx, vals) in &out.block_streams_bf16 {
                            w_u64(&mut sock, *bidx as u64)?;
                            w_u16_vec(&mut sock, vals)?;
                        }
                    }
                    Err(e) => {
                        transport.abort();
                        let _ = w_u64(&mut sock, RC_ERR);
                        let _ = w_str(&mut sock, &e);
                        run_err = Some(e);
                        break;
                    }
                }
            }
            RC_OP_MTP => {
                let lane = r_u64(&mut sock)? as usize;
                let mtp_pos = r_u64(&mut sock)?;
                let compute_logits = r_u64(&mut sock)? != 0;
                let tok_ids = r_i32_vec(&mut sock)?;
                let h_bf16 = r_u16_vec(&mut sock)?;
                let res = backend.run_mtp_batch(lane, mtp_pos, &tok_ids, &h_bf16, compute_logits);
                match res {
                    Ok((out_h, argmax, logits)) => {
                        w_u64(&mut sock, RC_OK)?;
                        w_u16_vec(&mut sock, &out_h)?;
                        w_i32_vec(&mut sock, &argmax)?;
                        w_f32_vec(&mut sock, &logits)?;
                    }
                    Err(e) => {
                        let _ = w_u64(&mut sock, RC_ERR);
                        let _ = w_str(&mut sock, &e);
                        run_err = Some(e);
                        break;
                    }
                }
            }
            other => {
                run_err = Some(format!("unexpected ref-worker op {other}"));
                break;
            }
        }
    }

    transport.abort();
    let d_res = backend.drain_and_close();
    let t_res = transport.close();
    match (run_err, d_res, t_res) {
        (None, Ok(()), Ok(())) => {
            let _ = w_u64(&mut sock, RC_OK);
            Ok(())
        }
        (r, d, t) => {
            let mut errs = Vec::new();
            if let Some(e) = r {
                errs.push(e);
            }
            if let Err(e) = d {
                errs.push(e);
            }
            if let Err(e) = t {
                errs.push(e);
            }
            Err(errs.join("; "))
        }
    }
}

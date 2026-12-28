//! Wide V2 FP8-143 qualification runner (`--nc-direct-check wide-v2`).

use super::common::*;
use super::*;

/// Real-silicon qualification of V2 FP8-143 SRAM-B (and HBM double-buffer) living-row experts
/// behind `WideMoeSchedule` (`for_reading` & `for_writing`) on `open_compact_mme_reports`
/// (`dca3b856`, same firmware N4 runs):
/// - Real Nano Block 3 (`L05`), Real Flash Block 3 (`L05`), Block 9 (`L16`), Block 30 (`L53`)
/// - Proves 0 differing bits across `T = 1, 4, 8, 32, 37@17, 256, 1,024`, mixed `[1x37] == [37]`,
///   and `SRAM-B == HBM` double-buffer, plus `cos >= 0.999` vs N1 FP32 references and 0 NaNs
/// - Measures single-launch & streamed `us/layer`, SPMU HBM GB/s, and exact load-time HBM savings.
///
/// Invoked via `--nc-direct-check wide-v2:<flash_dir>:<ref_root> <kernels_dir> <nano_dir> <h6_path>`.
pub fn run_wide_v2_qual(
    kernels_dir: &Path,
    nano_dir: &Path,
    args_spec: &str,
    h6_path: &Path,
    compare_layouts: bool,
) -> Result<(), String> {
    let parts: Vec<&str> = args_spec.split(':').collect();
    if parts.len() != 2 {
        return Err(format!("wide-v2 expects <flash_dir>:<ref_root>, got '{args_spec}'"));
    }
    let flash_dir = Path::new(parts[0]);
    let ref_root = Path::new(parts[1]);
    let _grant = direct_owner::acquire(None)?;
    let live_rep = LiveReporter::for_active_device(nano_dir);
    live_rep.set_phase("loading", "nc-direct-check wide-v2");

    let h6_bytes = direct_load::load_h6(h6_path).map_err(|e| e.to_string())?;
    let texts = TableTexts::load(&DEFS, kernels_dir).map_err(|e| e.to_string())?;

    let buffer_bytes: u64 = if compare_layouts { 14 << 30 } else { 8400 << 20 };
    let arena_bytes = buffer_bytes + (200 << 20);
    let config = direct_owner::routed_config(arena_bytes + routes::SETUP, 0)?;
    let mut session = routes::opened(DagSession::open_compact_mme_reports(config).map_err(|e| format!("open compact reports session: {e}"))?)
        .map_err(|e| format!("routes::opened(reports): {e}"))?;

    let res = (|| -> Result<(), String> {
        session
            .set_mme_report_limit(MME_REPORT_LIMIT)
            .map_err(|e| format!("set_mme_report_limit: {e}"))?;
        session
            .set_mme_completion_reports(true)
            .map_err(|e| format!("enable MME completion reports: {e}"))?;
        session
            .install_h6(
                &Coefficients::verify(H6_VERSION, &h6_bytes)
                    .map_err(|e| format!("verify H6: {e}"))?,
            )
            .map_err(|e| format!("install H6: {e}"))?;
        let kernels = texts.stage(&mut session).map_err(|e| e.to_string())?;
        let buf = session
            .alloc_hbm_aligned(buffer_bytes, 4096)
            .map_err(|e| format!("alloc V2 qualification buffer: {e}"))?;
        let sram_buf = session
            .alloc_sram_aligned(46 << 20, 4096)
            .map_err(|e| format!("alloc 46 MiB transient SRAM: {e}"))?;
        let sram_arena = sram_buf.span();
        let mut meter = Meter::of_this_card();

        let nano_ref = ref_root.join("nano").join("capital");
        let nano_chat = ref_root.join("nano").join("chat_sys_high");
        let flash_ref = ref_root.join("flash").join("capital");
        let flash_chat = ref_root.join("flash").join("chat_sys_high");

        println!("\n================================================================================");
        println!("=== NemoChonk WideMoeSchedule V2 Pass 4b FP8-143 SRAM-B Qualification ===");
        println!("================================================================================");

        // (tag, model_dir, primary_ref, extra_ref, blk_idx, check_hbm_parity, run_mix37)
        let targets: [(&str, &Path, &Path, &Path, usize, bool, bool); 6] = [
            ("nano-blk03", nano_dir, nano_ref.as_path(), nano_chat.as_path(), 3, true, true),
            ("nano-blk15", nano_dir, nano_chat.as_path(), nano_ref.as_path(), 15, false, false),
            ("flash-blk03", flash_dir, flash_chat.as_path(), flash_ref.as_path(), 3, true, true),
            ("flash-blk09", flash_dir, flash_chat.as_path(), flash_ref.as_path(), 9, false, false),
            ("flash-blk17", flash_dir, flash_ref.as_path(), flash_chat.as_path(), 17, false, false),
            ("flash-blk30", flash_dir, flash_chat.as_path(), flash_ref.as_path(), 30, false, false),
        ];

        // Reuse the same HBM allocation. Reopening the checkpoint and scanning
        // again exercises a clean reload, including every row of mixed tiles.
        let mut baseline = HashMap::new();
        let passes = if compare_layouts { 3 } else { 1 };
        for ((tag, model_dir, cap_ref, extra_ref, blk_idx, check_hbm, run_mix37), pass) in
            targets.into_iter().flat_map(|target| (0..passes).map(move |p| (target, p)))
        {
            if pass == 0 {
                baseline.clear();
            }
            let layout = ["packed", "expanded", "expanded reload"][pass];
            println!("V2 layout {layout} {tag}");
            live_rep.set_phase("verify", &format!("wide-v2 {tag}"));
            let spec = NemoChonkSpec::from_dir(model_dir)
                .map_err(|e| format!("{tag} NemoChonkSpec: {e}"))?;
            let store = SafetensorsStore::open(model_dir)
                .map_err(|e| format!("{tag} SafetensorsStore: {e}"))?;
            let blk = &spec.blocks[blk_idx];
            let cfg = MoeBlockConfig::from_block(&spec, blk)?;
            let base_plan = MoeWeightsPlan::from_block(&spec, blk)?;

            let d = cfg.dim;
            let s = cfg.num_streams;
            let row_elems = (d as usize) * (s as usize);
            let row_bytes = row_elems * 2;
            let max_t = 1024u32;

            let prev_path = cap_ref.join(format!("decode_00_block_{:02}_streams_out.npy", blk_idx - 1));
            let mx_path = cap_ref.join(format!("decode_00_block_{:02}_mixer_out.npy", blk_idx));
            let out_ref_path = cap_ref.join(format!("decode_00_block_{:02}_streams_out.npy", blk_idx));
            let has_exact_ref = prev_path.is_file() && mx_path.is_file() && out_ref_path.is_file();
            let (dec0_bi, dec0_mx, dec0_ref_opt) = if has_exact_ref {
                (read_npy_f32(&prev_path)?, read_npy_f32(&mx_path)?, Some(read_npy_f32(&out_ref_path)?))
            } else {
                (
                    read_npy_f32(&cap_ref.join("decode_00_block_02_streams_out.npy"))?,
                    read_npy_f32(&cap_ref.join("decode_00_block_03_mixer_out.npy"))?,
                    None,
                )
            };

            let mut pool_bi: Vec<Vec<u8>> = vec![f32_to_bf16_bytes(&dec0_bi)];
            let mut pool_mx: Vec<Vec<u8>> = vec![f32_to_bf16_bytes(&dec0_mx)];
            for src_dir in [cap_ref, extra_ref] {
                let pb = src_dir.join(format!("prefill_block_{:02}_streams_out.npy", if has_exact_ref { blk_idx - 1 } else { 2 }));
                let pm = src_dir.join(format!("prefill_block_{:02}_mixer_out.npy", if has_exact_ref { blk_idx } else { 3 }));
                if pb.is_file() && pm.is_file() {
                    let bi_all = read_npy_f32(&pb)?;
                    let mx_all = read_npy_f32(&pm)?;
                    for ti in 0..(bi_all.len() / row_elems) {
                        pool_bi.push(f32_to_bf16_bytes(&bi_all[ti * row_elems..(ti + 1) * row_elems]));
                        pool_mx.push(f32_to_bf16_bytes(&mx_all[ti * (d as usize)..(ti + 1) * (d as usize)]));
                    }
                }
            }

            let t_load = Instant::now();
            let scan = scan_moe_live_weights(&base_plan, blk, &store)?;
            let v2_plan = V2Fp8WeightsPlan::from_scan(&base_plan, &scan)?;
            let v2_plan = if pass == 0 { v2_plan } else { v2_plan.expanded()? };
            let mut bump = Bump::new(buf);
            let s_mw = bump.alloc(v2_plan.total_bytes)?;
            let up_stats = upload_moe_block_weights_v2(
                &mut session,
                buf,
                bump.offset(s_mw),
                &v2_plan,
                &scan,
                blk,
                &store,
            )?;
            let (mw, v2_spans) = v2_plan.bind(s_mw)?;
            if up_stats.w1_flushed_blks != 0 || up_stats.w2_flushed_blks != 0 {
                return Err(format!(
                    "{tag}: Pass 4b requires 0 flushed weights, got w1={} w2={}",
                    up_stats.w1_flushed_blks, up_stats.w2_flushed_blks
                ));
            }
            println!(
                "\n--- {tag} (blk {blk_idx:02}, d_exp {} -> live {}, dead {:.1}%, HBM {:.2} -> {:.2} GiB [-{:.0} MiB], flush=0/0 ovf_blks={} ovf_entries={}, pack+up {:.2} s) ---",
                cfg.expert_hidden_dim,
                v2_spans.d_exp_live,
                scan.dead_fraction() * 100.0,
                base_plan.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                v2_plan.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                up_stats.saved_bytes as f64 / (1024.0 * 1024.0),
                up_stats.w2_ovf_blks,
                up_stats.w2_ovf_entries,
                t_load.elapsed().as_secs_f64(),
            );

            let s_bi_all = bump.alloc(u64::from(max_t) * row_bytes as u64)?;
            let s_mx_all = bump.alloc(u64::from(max_t) * u64::from(d) * 2)?;
            let s_pm_all = bump.alloc(u64::from(max_t) * row_bytes as u64)?;
            let s_out_all = bump.alloc(u64::from(max_t) * row_bytes as u64)?;
            let sc_max = WideMoeScratchLayout::max_bytes_for_v2(&cfg, max_t, false, v2_spans.d_exp_live)?;
            let s_sc = bump.alloc(sc_max)?;

            let mixer_wr = &blk.residual.writes[0];
            let s_mwl = bump.alloc(u64::from(s) * 4)?;
            let s_mrl = bump.alloc(u64::from(s) * 4)?;
            upload_spec_f32_vec(&mut session, buf, &bump, s_mwl, &store, &mixer_wr.write_logit)?;
            upload_spec_f32_vec(&mut session, buf, &bump, s_mrl, &store, &mixer_wr.retention_logit)?;

            let mut run_v2 = |t: u32, target_row: usize, storage: BankStorage, do_bench: bool| -> Result<(Vec<u16>, f64, f64, Option<f64>, usize, u32, u32), String> {
                let mut bi_buf = Vec::with_capacity((t as usize) * row_bytes);
                let mut mx_buf = Vec::with_capacity((t as usize) * (d as usize) * 2);
                for r in 0..(t as usize) {
                    let src = if r == target_row {
                        0
                    } else if pool_bi.len() > 1 {
                        1 + (r % (pool_bi.len() - 1))
                    } else {
                        0
                    };
                    bi_buf.extend_from_slice(&pool_bi[src]);
                    mx_buf.extend_from_slice(&pool_mx[src]);
                }
                let s_bi = s_bi_all.subspan(0, bi_buf.len() as u64).map_err(|e| e.to_string())?;
                let s_mx = s_mx_all.subspan(0, mx_buf.len() as u64).map_err(|e| e.to_string())?;
                let s_pm = s_pm_all.subspan(0, bi_buf.len() as u64).map_err(|e| e.to_string())?;
                let s_out = s_out_all.subspan(0, bi_buf.len() as u64).map_err(|e| e.to_string())?;
                upload(&mut session, buf, &bump, s_bi, &bi_buf)?;
                upload(&mut session, buf, &bump, s_mx, &mx_buf)?;
                run_one_dag(&mut session, |b| {
                    let launcher = SessionLauncher { binder: b, kernels: &kernels };
                    let mut nodes = Vec::new();
                    let _ = emit_wres_write(
                        &launcher, d, s, t, cfg.max_forget, s_bi, s_mx, s_mwl, s_mrl, s_pm, &[], &mut nodes,
                    )?;
                    Ok(nodes)
                })?;

                let opts = WideMoeOptions { storage, scales_normal: [true, true] };
                let sched = if t <= 8 {
                    WideMoeSchedule::for_writing(&cfg, s_sc, None, t, opts, WideMoeBackend::V2Fp8(v2_spans))?
                } else {
                    WideMoeSchedule::for_reading(&cfg, s_sc, None, t, opts, WideMoeBackend::V2Fp8(v2_spans))?
                };
                let (vp, _, _) = sched.v2.unwrap();
                let n_prog = sched.program_count();
                let mut dags = Vec::with_capacity(n_prog);
                for pi in 0..n_prog {
                    let dag = match sched.prepare_program(&mut session, &kernels, pi, &cfg, &mw, s_bi, s_pm, s_out) {
                        Ok(d) => d,
                        Err(e) => {
                            for prev in dags { let _ = session.release(prev); }
                            return Err(format!("{tag} T={t} p={pi} prepare: {e}"));
                        }
                    };
                    if let Err(e) = session.verify_program(&dag) {
                        let _ = session.release(dag);
                        for prev in dags { let _ = session.release(prev); }
                        return Err(format!("{tag} T={t} p={pi} verify: {e}"));
                    }
                    dags.push(dag);
                }

                let run_res = (|| -> Result<(Vec<u16>, f64, f64, Option<f64>), String> {
                    let refs: Vec<&PreparedDag> = dags.iter().collect();
                    session.run_sequence_streamed(&refs).map_err(|e| format!("{tag} T={t} run: {e}"))?;
                    let got = bytes_to_u16s(&download(&mut session, buf, &bump, s_out)?);
                    if !do_bench {
                        return Ok((got, 0.0, 0.0, None));
                    }
                    let (w_s, i_s, sh, lg) = if t <= 8 {
                        (4, 16, 8, 40)
                    } else if t <= 64 {
                        (2, 8, 4, 16)
                    } else {
                        (1, 4, 2, 6)
                    };
                    let su = time_single_seq_us(&mut session, &refs, w_s, i_s)?;
                    let du = time_streamed_seq_delta_us(&mut session, &refs, sh, lg)?;
                    let seq_m: Vec<&PreparedDag> = refs.iter().copied().cycle().take(refs.len() * lg).collect();
                    let _ = meter.at(Report::Begin);
                    session.run_sequence_streamed(&seq_m).map_err(|e| format!("{tag} meter: {e}"))?;
                    let gbps = meter.at(Report::End).and_then(|c| {
                        if c.secs > 0.0 { Some(c.bytes() / c.secs / 1e9) } else { None }
                    });
                    Ok((got, su, du, gbps))
                })();
                let mut rel_err = Ok(());
                for dag in dags {
                    if let Err(e) = session.release(dag) {
                        rel_err = Err(format!("{tag} T={t} release: {e}"));
                    }
                }
                let (got, su, du, gbps) = run_res?;
                rel_err?;
                Ok((got, su, du, gbps, n_prog, vp.n_waves, vp.w_exp))
            };

            println!("  Width  | Bank | Progs Waves W | Single us | Stream us | us/tok | HBM GB/s | Check");
            let mut base_row0: Vec<u16> = Vec::new();
            let mut got_t37_all: Vec<u16> = Vec::new();
            let sram_st = BankStorage::SramBDoubleBuffer { sram_arena };

            for &(t, target_row, do_bench) in &[
                (1u32, 0usize, true),
                (4, 0, true),
                (8, 0, true),
                (32, 0, true),
                (37, 17, false),
                (256, 0, true),
                (1024, 0, true),
            ] {
                let (all_out, su, du, gbps, n_prog, nw, w_exp) = run_v2(t, target_row, sram_st, do_bench)?;
                if compare_layouts {
                    if all_out.iter().any(|&x| !bf16_to_f32(x).is_finite()) {
                        return Err(format!("{tag} {layout} T={t} nonfinite output"));
                    }
                    if pass == 0 {
                        baseline.insert(t, all_out.clone());
                    } else if baseline.get(&t) != Some(&all_out) {
                        return Err(format!("{tag} {layout} T={t} differs from packed output"));
                    } else {
                        println!("  {layout} T={t}: 0/{} BF16 words differ from packed", all_out.len());
                    }
                }
                let slice = all_out[target_row * row_elems..(target_row + 1) * row_elems].to_vec();
                let status = if t == 1 {
                    base_row0 = slice.clone();
                    if let Some(ref_f32) = &dec0_ref_opt {
                        let st = compare_bf16_vs_f32(&slice, ref_f32)?;
                        if st.nans != 0 || st.cos < 0.9990 {
                            return Err(format!("{tag} T=1 vs N1 ref FAILED: cos={:.6} rel={:.5} nans={}", st.cos, st.rel_l2, st.nans));
                        }
                        format!("N1 ref cos={:.6} rel={:.5} nans=0 [PASS]", st.cos, st.rel_l2)
                    } else {
                        let nans = slice.iter().filter(|&&b| !bf16_to_f32(b).is_finite()).count();
                        if nans != 0 {
                            return Err(format!("{tag} T=1 has {nans} NaNs"));
                        }
                        "finite nans=0 [PASS]".into()
                    }
                } else {
                    let diffs = slice.iter().zip(&base_row0).filter(|(a, b)| a != b).count();
                    if diffs != 0 {
                        return Err(format!("{tag} T={t}@{target_row} bit-identity FAILED vs T=1: {diffs}/{row_elems} diffs!"));
                    }
                    if t == 37 {
                        got_t37_all = all_out;
                    }
                    format!("0/{row_elems} diffs vs T=1 [PASS]")
                };
                let gbps_s = match gbps {
                    Some(g) => format!("{g:5.0} ({:4.1}%)", g / GAUDI2_PEAK_HBM_GBPS * 100.0),
                    None => "    -       ".into(),
                };
                if do_bench {
                    println!(
                        "  T={t:<4} | SRAM | {n_prog:5} {nw:5} {w_exp:1} | {su:9.1} | {du:9.1} | {:6.2} | {gbps_s} | {status}",
                        du / f64::from(t),
                    );
                } else {
                    println!("  T={t:<4} | SRAM | {n_prog:5} {nw:5} {w_exp:1} |      -    |      -    |    -   |     -        | {status}");
                }
            }

            if check_hbm {
                for &t in &[1u32, 4] {
                    let (out_hbm, su, du, gbps, n_prog, nw, w_exp) =
                        run_v2(t, 0, BankStorage::HbmDoubleBuffer, true)?;
                    let diffs = out_hbm[..row_elems].iter().zip(&base_row0).filter(|(a, b)| a != b).count();
                    if diffs != 0 {
                        return Err(format!("{tag} HBM T={t} differs from SRAM T=1: {diffs} diffs!"));
                    }
                    let gbps_s = gbps.map_or("    -       ".into(), |g| format!("{g:5.0} ({:4.1}%)", g / GAUDI2_PEAK_HBM_GBPS * 100.0));
                    println!(
                        "  T={t:<4} | HBM  | {n_prog:5} {nw:5} {w_exp:1} | {su:9.1} | {du:9.1} | {:6.2} | {gbps_s} | 0/{row_elems} diffs vs SRAM [PASS]",
                        du / f64::from(t),
                    );
                }
            }

            if run_mix37 {
                let s_bi1 = s_bi_all.subspan(0, row_bytes as u64).map_err(|e| e.to_string())?;
                let s_mx1 = s_mx_all.subspan(0, u64::from(d) * 2).map_err(|e| e.to_string())?;
                let s_pm1 = s_pm_all.subspan(0, row_bytes as u64).map_err(|e| e.to_string())?;
                let s_out1 = s_out_all.subspan(0, row_bytes as u64).map_err(|e| e.to_string())?;
                let dag_pm1 = session
                    .prepare(|b| {
                        let launcher = SessionLauncher { binder: b, kernels: &kernels };
                        let mut nodes = Vec::new();
                        let _ = emit_wres_write(&launcher, d, s, 1, cfg.max_forget, s_bi1, s_mx1, s_mwl, s_mrl, s_pm1, &[], &mut nodes)
                            .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
                        Ok(nodes)
                    })
                    .map_err(|e| format!("{tag} prepare pm1: {e}"))?;
                let sched_t1 = WideMoeSchedule::for_reading(
                    &cfg, s_sc, None, 1,
                    WideMoeOptions { storage: sram_st, scales_normal: [true, true] },
                    WideMoeBackend::V2Fp8(v2_spans),
                )?;
                let dag_t1 = sched_t1.prepare_program(&mut session, &kernels, 0, &cfg, &mw, s_bi1, s_pm1, s_out1)?;
                let mix_res = (|| -> Result<(), String> {
                    let mut total_diffs = 0usize;
                    for r in 0..37usize {
                        let src = if r == 17 { 0 } else if pool_bi.len() > 1 { 1 + (r % (pool_bi.len() - 1)) } else { 0 };
                        upload(&mut session, buf, &bump, s_bi1, &pool_bi[src])?;
                        upload(&mut session, buf, &bump, s_mx1, &pool_mx[src])?;
                        session.run_sequence(&[&dag_pm1]).map_err(|e| format!("pm1 r={r}: {e}"))?;
                        session.run_sequence(&[&dag_t1]).map_err(|e| format!("v2 t1 r={r}: {e}"))?;
                        let single_r = bytes_to_u16s(&download(&mut session, buf, &bump, s_out1)?);
                        let batch_r = &got_t37_all[r * row_elems..(r + 1) * row_elems];
                        total_diffs += single_r.iter().zip(batch_r).filter(|(a, b)| a != b).count();
                    }
                    if total_diffs != 0 {
                        return Err(format!("{tag} mixed-tile [1x37] vs [37] FAILED: {total_diffs} diffs!"));
                    }
                    println!("  [PASS] {tag} mixed-tile [1x37] == [37]: 0/{} differing bits!", 37 * row_elems);
                    Ok(())
                })();
                let _ = session.release(dag_t1);
                let _ = session.release(dag_pm1);
                mix_res?;
            }
        }
        Ok(())
    })();

    live_rep.set_phase("closing", "draining and closing wide-v2 session");
    let _looked = reports::last_look(&mut session);
    let close_res = session.close().map_err(|e| format!("close session: {e}"));
    direct_owner::finish_command(res, close_res)
}


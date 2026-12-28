//! Wide live-expert qualification runner (`--nc-direct-check wide-live`).

use super::common::*;
use super::*;

/// Real-silicon qualification of load-time dead-channel compaction (`mxfp4_deq_{w1,w2}_live` +
/// `WideMoeSchedule::new_with_live`) across real Nano Block 3 (`L05`), real Flash Block 3 (`L05`,
/// ~64% dead, `d_exp_live=5120`), real Flash Block 7 (`L12`, ~74% dead, `d_exp_live=2816`, `p_w1=1,p_w2=2`),
/// and real Flash Block 9 (`L16`, ~76% dead, `d_exp_live=2048`, `p_w1=1,p_w2=1`).
///
/// Proves:
/// - Exact HBM savings & compacted `(d_exp_live, p_w1, p_w2)` per layer
/// - Ground-truth numerical accuracy (`cos >= 0.9995` vs N1 CPU FP32 ref or `cos >= 0.99999` vs full uncompacted on card)
/// - **0 differing bits** across ALL widths `T = 1 == 4 == 8 == 32 == 37@row17 == 256 == 1,024`
///   and mixed `[1x37] == [37]` on real scattered inputs
/// - Real HL-225 streamed `us/layer` across all widths for B1 HBM double-buffer.
pub fn run_wide_live_qual(
    kernels_dir: &Path,
    nano_dir: &Path,
    args_spec: &str,
    h6_path: &Path,
) -> Result<(), String> {
    let parts: Vec<&str> = args_spec.split(':').collect();
    if parts.len() != 2 {
        return Err(format!(
            "wide-live expects <flash_dir>:<ref_root>, got '{args_spec}'"
        ));
    }
    let flash_dir = Path::new(parts[0]);
    let ref_root = Path::new(parts[1]);
    let _grant = direct_owner::acquire(None)?;
    let live_rep = LiveReporter::for_active_device(nano_dir);
    live_rep.set_phase("loading", "nc-direct-check wide-live");

    let h6_bytes = direct_load::load_h6(h6_path).map_err(|e| e.to_string())?;
    let texts = TableTexts::load(&DEFS, kernels_dir).map_err(|e| e.to_string())?;

    let arena_bytes: u64 = 7800 << 20;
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
        let mut routes = Routes::open(&mut session).map_err(|e| format!("Routes::open: {e}"))?;
        let buf = session
            .alloc_hbm_aligned(7600 << 20, 4096)
            .map_err(|e| format!("alloc 7.6 GiB HBM: {e}"))?;

        let nano_ref = ref_root.join("nano").join("capital");
        let nano_chat = ref_root.join("nano").join("chat_sys_high");
        let flash_ref = ref_root.join("flash").join("capital");
        let flash_chat = ref_root.join("flash").join("chat_sys_high");

        println!("\n================================================================================");
        println!("=== NemoChonk Dead-Channel Compaction (Live MXFP4) Real-Silicon Qualification ===");
        println!("================================================================================");

        let targets: [(&str, &Path, &Path, &Path, usize, bool); 4] = [
            ("nano-blk03", nano_dir, nano_ref.as_path(), nano_chat.as_path(), 3, true),
            ("flash-blk03", flash_dir, flash_ref.as_path(), flash_chat.as_path(), 3, true),
            ("flash-blk07", flash_dir, flash_ref.as_path(), flash_chat.as_path(), 7, false),
            ("flash-blk09", flash_dir, flash_ref.as_path(), flash_chat.as_path(), 9, true),
        ];

        for (tag, model_dir, cap_ref, extra_ref, blk_idx, run_mix37) in targets {
            live_rep.set_phase("verify", &format!("wide-live {tag}"));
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

            // Load real scattered inputs from N1's ref dumps (use blk_idx dumps if available,
            // otherwise fall back to block 03 realistic hidden distributions + direct uncompacted check!).
            let prev_path = cap_ref.join(format!("decode_00_block_{:02}_streams_out.npy", blk_idx - 1));
            let mx_path = cap_ref.join(format!("decode_00_block_{:02}_mixer_out.npy", blk_idx));
            let out_ref_path = cap_ref.join(format!("decode_00_block_{:02}_streams_out.npy", blk_idx));
            let has_exact_ref = prev_path.is_file() && mx_path.is_file() && out_ref_path.is_file();

            let (dec0_bi_f32, dec0_mx_f32, dec0_ref_opt) = if has_exact_ref {
                (
                    read_npy_f32(&prev_path)?,
                    read_npy_f32(&mx_path)?,
                    Some(read_npy_f32(&out_ref_path)?),
                )
            } else {
                (
                    read_npy_f32(&cap_ref.join("decode_00_block_02_streams_out.npy"))?,
                    read_npy_f32(&cap_ref.join("decode_00_block_03_mixer_out.npy"))?,
                    None,
                )
            };

            let mut pool_bi: Vec<Vec<u8>> = vec![f32_to_bf16_bytes(&dec0_bi_f32)];
            let mut pool_mx: Vec<Vec<u8>> = vec![f32_to_bf16_bytes(&dec0_mx_f32)];
            for src_dir in [cap_ref, extra_ref] {
                let p_bi = src_dir.join(format!(
                    "prefill_block_{:02}_streams_out.npy",
                    if has_exact_ref { blk_idx - 1 } else { 2 }
                ));
                let p_mx = src_dir.join(format!(
                    "prefill_block_{:02}_mixer_out.npy",
                    if has_exact_ref { blk_idx } else { 3 }
                ));
                if p_bi.is_file() && p_mx.is_file() {
                    let bi_all = read_npy_f32(&p_bi)?;
                    let mx_all = read_npy_f32(&p_mx)?;
                    let nt = bi_all.len() / row_elems;
                    for ti in 0..nt {
                        pool_bi.push(f32_to_bf16_bytes(&bi_all[ti * row_elems..(ti + 1) * row_elems]));
                        pool_mx.push(f32_to_bf16_bytes(&mx_all[ti * (d as usize)..(ti + 1) * (d as usize)]));
                    }
                }
            }

            // If no N1 ref exists for this block, run full uncompacted T=1 on card FIRST to get
            // an exact apples-to-apples card ground truth before loading the compacted version!
            let uncomp_t1_opt: Option<Vec<u16>> = if dec0_ref_opt.is_none() {
                let mut b_ref = Bump::new(buf);
                let s_mw = b_ref.alloc(base_plan.total_bytes)?;
                let sc_norm_full = upload_moe_block_weights_checked(
                    &mut session,
                    buf,
                    b_ref.offset(s_mw),
                    &base_plan,
                    blk,
                    &store,
                )?;
                let mw_full = base_plan.bind(s_mw)?;
                let s_bi = b_ref.alloc(row_bytes as u64)?;
                let s_mx = b_ref.alloc(u64::from(d) * 2)?;
                let s_pm = b_ref.alloc(row_bytes as u64)?;
                let s_out = b_ref.alloc(row_bytes as u64)?;
                let sc_full = WideMoeScratchLayout::plan(&cfg, 1, false)?;
                let s_sc = b_ref.alloc(sc_full.total_bytes)?;
                let mixer_wr = &blk.residual.writes[0];
                let s_mwl = b_ref.alloc(u64::from(s) * 4)?;
                let s_mrl = b_ref.alloc(u64::from(s) * 4)?;
                upload_spec_f32_vec(&mut session, buf, &b_ref, s_mwl, &store, &mixer_wr.write_logit)?;
                upload_spec_f32_vec(&mut session, buf, &b_ref, s_mrl, &store, &mixer_wr.retention_logit)?;
                upload(&mut session, buf, &b_ref, s_bi, &pool_bi[0])?;
                upload(&mut session, buf, &b_ref, s_mx, &pool_mx[0])?;
                run_one_dag(&mut session, |b| {
                    let launcher = SessionLauncher { binder: b, kernels: &kernels };
                    let mut nodes = Vec::new();
                    let _ = emit_wres_write(
                        &launcher, d, s, 1, cfg.max_forget, s_bi, s_mx, s_mwl, s_mrl, s_pm, &[], &mut nodes,
                    )?;
                    Ok(nodes)
                })?;
                let sched = WideMoeSchedule::new(
                    &cfg,
                    s_sc,
                    &mut routes,
                    1,
                    WideMoeOptions { storage: BankStorage::HbmDoubleBuffer, scales_normal: sc_norm_full },
                )?;
                let dag = session
                    .prepare_tiled_mixed_pipeline(|b| {
                        let launcher = SessionLauncher { binder: b, kernels: &kernels };
                        sched
                            .emit_program(0, &launcher, &cfg, &mw_full, s_bi, s_pm, s_out)
                            .map_err(|e| -> Box<dyn std::error::Error> { e.into() })
                    })
                    .map_err(|e| format!("{tag} uncomp prepare: {e}"))?;
                let run_r = session.run_sequence_streamed(&[&dag]).map_err(|e| format!("{tag} uncomp run: {e}"));
                let out_u16 = if run_r.is_ok() {
                    Some(bytes_to_u16s(&download(&mut session, buf, &b_ref, s_out)?))
                } else {
                    None
                };
                session.release(dag).map_err(|e| format!("{tag} uncomp release: {e}"))?;
                run_r?;
                out_u16
            } else {
                None
            };

            // Scan & upload live-compacted weights!
            let t_scan = Instant::now();
            let scan = scan_moe_live_weights(&base_plan, blk, &store)?;
            let scan_s = t_scan.elapsed().as_secs_f64();
            if !scan.worth_compacting {
                return Err(format!("{tag}: expected dead channels to compact, got 0% dead"));
            }
            let live_plan = MoeLiveWeightsPlan::from_scan(&base_plan, &scan)?;
            let mut bump = Bump::new(buf);
            let t_up = Instant::now();
            let s_mw = bump.alloc(live_plan.total_bytes)?;
            let scales_normal = upload_moe_block_weights_live(
                &mut session,
                buf,
                bump.offset(s_mw),
                &live_plan,
                &scan,
                blk,
                &store,
            )?;
            let (mw, live_spans) = live_plan.bind(s_mw)?;
            println!(
                "\n[{tag}] dead={:.1}% (live min={} mean={:.1} max={} -> d_exp_live={}/{}) HBM {:.1} -> {:.1} MiB (saved {:.1} MiB) scan={:.2}s up={:.2}s",
                100.0 * scan.dead_fraction(),
                scan.min_live,
                (scan.sum_live as f64) / (cfg.num_experts as f64),
                scan.max_live,
                scan.d_exp_live,
                cfg.expert_hidden_dim,
                base_plan.total_bytes as f64 / (1024.0 * 1024.0),
                live_plan.total_bytes as f64 / (1024.0 * 1024.0),
                live_plan.saved_bytes as f64 / (1024.0 * 1024.0),
                scan_s,
                t_up.elapsed().as_secs_f64(),
            );

            let sc_max = WideMoeScratchLayout::max_bytes_for_live(
                &cfg,
                max_t,
                false,
                Some(live_spans.d_exp_live),
            )?;
            let s_bi_all = bump.alloc(u64::from(max_t) * row_bytes as u64)?;
            let s_mx_all = bump.alloc(u64::from(max_t) * u64::from(d) * 2)?;
            let s_pm_all = bump.alloc(u64::from(max_t) * row_bytes as u64)?;
            let s_out_all = bump.alloc(u64::from(max_t) * row_bytes as u64)?;
            let s_sc = bump.alloc(sc_max)?;

            let mixer_wr = &blk.residual.writes[0];
            let s_mwl = bump.alloc(u64::from(s) * 4)?;
            let s_mrl = bump.alloc(u64::from(s) * 4)?;
            upload_spec_f32_vec(&mut session, buf, &bump, s_mwl, &store, &mixer_wr.write_logit)?;
            upload_spec_f32_vec(&mut session, buf, &bump, s_mrl, &store, &mixer_wr.retention_logit)?;

            let mut run_width = |t: u32, target_row: usize, do_bench: bool| -> Result<(Vec<u16>, f64, f64, crate::engine::nemochonk::experts::wide::WidePlan, usize), String> {
                let mut bi_host = Vec::with_capacity((t as usize) * row_bytes);
                let mut mx_host = Vec::with_capacity((t as usize) * (d as usize) * 2);
                for r in 0..(t as usize) {
                    let src = if r == target_row {
                        0
                    } else if pool_bi.len() > 1 {
                        1 + (r % (pool_bi.len() - 1))
                    } else {
                        0
                    };
                    bi_host.extend_from_slice(&pool_bi[src]);
                    mx_host.extend_from_slice(&pool_mx[src]);
                }
                let st_len = u64::from(t) * row_bytes as u64;
                let mx_len = u64::from(t) * u64::from(d) * 2;
                let s_bi = s_bi_all.subspan(0, st_len).map_err(|e| e.to_string())?;
                let s_mx = s_mx_all.subspan(0, mx_len).map_err(|e| e.to_string())?;
                let s_pm = s_pm_all.subspan(0, st_len).map_err(|e| e.to_string())?;
                let s_out = s_out_all.subspan(0, st_len).map_err(|e| e.to_string())?;
                upload(&mut session, buf, &bump, s_bi, &bi_host)?;
                upload(&mut session, buf, &bump, s_mx, &mx_host)?;
                run_one_dag(&mut session, |b| {
                    let launcher = SessionLauncher { binder: b, kernels: &kernels };
                    let mut nodes = Vec::new();
                    let _ = emit_wres_write(
                        &launcher, d, s, t, cfg.max_forget, s_bi, s_mx, s_mwl, s_mrl, s_pm, &[], &mut nodes,
                    )?;
                    Ok(nodes)
                })?;

                let sched = WideMoeSchedule::new_with_live(
                    &cfg,
                    s_sc,
                    &mut routes,
                    t,
                    WideMoeOptions { storage: BankStorage::HbmDoubleBuffer, scales_normal },
                    Some(live_spans),
                )?;
                let n_prog = sched.program_count();
                let mut dags = Vec::with_capacity(n_prog);
                for pi in 0..n_prog {
                    let dag = session
                        .prepare_tiled_mixed_pipeline(|b| {
                            let launcher = SessionLauncher { binder: b, kernels: &kernels };
                            sched
                                .emit_program(pi, &launcher, &cfg, &mw, s_bi, s_pm, s_out)
                                .map_err(|e| -> Box<dyn std::error::Error> { e.into() })
                        })
                        .map_err(|e| format!("{tag} T={t} p={pi}/{n_prog} prepare: {e}"));
                    let dag = match dag {
                        Ok(d) => d,
                        Err(err) => {
                            for prev in dags {
                                let _ = session.release(prev);
                            }
                            return Err(err);
                        }
                    };
                    if let Err(e) = session.verify_program(&dag) {
                        let _ = session.release(dag);
                        for prev in dags {
                            let _ = session.release(prev);
                        }
                        return Err(format!("{tag} T={t} p={pi} verify: {e}"));
                    }
                    dags.push(dag);
                }

                let run_res = (|| -> Result<(Vec<u16>, f64, f64), String> {
                    let refs: Vec<&PreparedDag> = dags.iter().collect();
                    session
                        .run_sequence_streamed(&refs)
                        .map_err(|e| format!("{tag} T={t} run_sequence_streamed: {e}"))?;
                    let got = bytes_to_u16s(&download(&mut session, buf, &bump, s_out)?);
                    let (single_us, stream_us) = if do_bench {
                        let (w_s, i_s, sh, lg) = if t <= 8 {
                            (4, 16, 8, 40)
                        } else if t <= 64 {
                            (2, 8, 4, 16)
                        } else {
                            (1, 4, 2, 6)
                        };
                        let su = time_single_seq_us(&mut session, &refs, w_s, i_s)?;
                        let du = time_streamed_seq_delta_us(&mut session, &refs, sh, lg)?;
                        (su, du)
                    } else {
                        (0.0, 0.0)
                    };
                    Ok((got, single_us, stream_us))
                })();
                let mut rel_err = Ok(());
                for dag in dags {
                    if let Err(e) = session.release(dag) {
                        rel_err = Err(format!("{tag} T={t} release: {e}"));
                    }
                }
                let (got, single_us, stream_us) = run_res?;
                rel_err?;
                Ok((got, single_us, stream_us, sched.plan, n_prog))
            };

            println!("  Width  | p1 p2 | Progs Waves W  S  | Single us | Stream us | us/tok | Bit-Identity / Ground Truth");
            let mut base_row0: Vec<u16> = Vec::new();
            let mut got_t37_all: Vec<u16> = Vec::new();

            for &(t, target_row, do_bench) in &[
                (1u32, 0usize, true),
                (4, 0, true),
                (8, 0, true),
                (32, 0, true),
                (37, 17, false),
                (256, 0, true),
                (1024, 0, true),
            ] {
                let (all_out, single_us, stream_us, plan, n_prog) = run_width(t, target_row, do_bench)?;
                let target_slice = all_out[target_row * row_elems..(target_row + 1) * row_elems].to_vec();
                let status = if t == 1 {
                    base_row0 = target_slice.clone();
                    if let Some(ref_f32) = &dec0_ref_opt {
                        let st = compare_bf16_vs_f32(&target_slice, ref_f32)?;
                        if st.nans != 0 || st.cos < 0.9995 {
                            return Err(format!(
                                "{tag} T=1 vs N1 ref FAILED: cos={:.6} rel={:.5} nans={}",
                                st.cos, st.rel_l2, st.nans
                            ));
                        }
                        format!("N1 ref cos={:.6} rel={:.5} nans=0", st.cos, st.rel_l2)
                    } else if let Some(uncomp) = &uncomp_t1_opt {
                        let uncomp_f32: Vec<f32> = uncomp.iter().map(|&b| bf16_to_f32(b)).collect();
                        let st = compare_bf16_vs_f32(&target_slice, &uncomp_f32)?;
                        let diffs = target_slice.iter().zip(uncomp).filter(|(a, b)| a != b).count();
                        if st.nans != 0 || st.cos < 0.99999 {
                            return Err(format!(
                                "{tag} T=1 live vs uncompacted FAILED: cos={:.7} rel={:.6} nans={}",
                                st.cos, st.rel_l2, st.nans
                            ));
                        }
                        format!("vs uncompacted cos={:.7} rel={:.6} (diffs={diffs}/{row_elems}) nans=0", st.cos, st.rel_l2)
                    } else {
                        "ok".into()
                    }
                } else {
                    let diffs = target_slice.iter().zip(&base_row0).filter(|(a, b)| a != b).count();
                    if diffs != 0 {
                        return Err(format!(
                            "{tag} T={t}@{target_row} bit-identity FAILED vs T=1: {diffs}/{row_elems} diffs!"
                        ));
                    }
                    if t == 37 {
                        got_t37_all = all_out;
                    }
                    format!("0/{row_elems} diffs vs T=1 [PASS]")
                };
                if do_bench {
                    println!(
                        "  T={t:<4} | {p1:2} {p2:2} | {n_prog:5} {nw:5} {w:2} {sw:2} | {single_us:9.1} | {stream_us:9.1} | {ut:6.2} | {status}",
                        p1 = plan.p_w1,
                        p2 = plan.p_w2,
                        nw = plan.n_waves,
                        w = plan.w_exp,
                        sw = plan.s_wave,
                        ut = stream_us / f64::from(t),
                    );
                } else {
                    println!(
                        "  T={t:<4} | {p1:2} {p2:2} | {n_prog:5} {nw:5} {w:2} {sw:2} |      -    |      -    |    -   | {status}",
                        p1 = plan.p_w1,
                        p2 = plan.p_w2,
                        nw = plan.n_waves,
                        w = plan.w_exp,
                        sw = plan.s_wave,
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
                        let _ = emit_wres_write(
                            &launcher, d, s, 1, cfg.max_forget, s_bi1, s_mx1, s_mwl, s_mrl, s_pm1, &[], &mut nodes,
                        )
                        .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;
                        Ok(nodes)
                    })
                    .map_err(|e| format!("{tag} prepare pm1: {e}"))?;
                let sched_t1 = WideMoeSchedule::new_with_live(
                    &cfg,
                    s_sc,
                    &mut routes,
                    1,
                    WideMoeOptions { storage: BankStorage::HbmDoubleBuffer, scales_normal },
                    Some(live_spans),
                )?;
                let mut dags_t1 = Vec::with_capacity(sched_t1.program_count());
                for pi in 0..sched_t1.program_count() {
                    let d_sub = session
                        .prepare_tiled_mixed_pipeline(|b| {
                            let launcher = SessionLauncher { binder: b, kernels: &kernels };
                            sched_t1
                                .emit_program(pi, &launcher, &cfg, &mw, s_bi1, s_pm1, s_out1)
                                .map_err(|e| -> Box<dyn std::error::Error> { e.into() })
                        })
                        .map_err(|e| format!("{tag} prepare t1 mix p={pi}: {e}"))?;
                    dags_t1.push(d_sub);
                }
                let mix_res = (|| -> Result<(), String> {
                    let refs_t1: Vec<&PreparedDag> = dags_t1.iter().collect();
                    let mut total_diffs = 0usize;
                    for r in 0..37usize {
                        let src = if r == 17 {
                            0
                        } else if pool_bi.len() > 1 {
                            1 + (r % (pool_bi.len() - 1))
                        } else {
                            0
                        };
                        upload(&mut session, buf, &bump, s_bi1, &pool_bi[src])?;
                        upload(&mut session, buf, &bump, s_mx1, &pool_mx[src])?;
                        session.run_sequence(&[&dag_pm1]).map_err(|e| format!("pm1 r={r}: {e}"))?;
                        session.run_sequence_streamed(&refs_t1).map_err(|e| format!("t1 r={r}: {e}"))?;
                        let single_r = bytes_to_u16s(&download(&mut session, buf, &bump, s_out1)?);
                        let batch_r = &got_t37_all[r * row_elems..(r + 1) * row_elems];
                        total_diffs += single_r.iter().zip(batch_r).filter(|(a, b)| a != b).count();
                    }
                    if total_diffs != 0 {
                        return Err(format!("{tag} mixed-tile [1x37] vs [37] FAILED: {total_diffs} diffs!"));
                    }
                    println!(
                        "  [PASS] {tag} mixed-tile [1x37] == [37]: 0/{} differing bits!",
                        37 * row_elems
                    );
                    Ok(())
                })();
                for d_sub in dags_t1 {
                    let _ = session.release(d_sub);
                }
                let _ = session.release(dag_pm1);
                mix_res?;
            }
        }
        Ok(())
    })();

    live_rep.set_phase("closing", "draining and closing wide-live session");
    let _looked = reports::last_look(&mut session);
    let close_res = session.close().map_err(|e| format!("close session: {e}"));
    direct_owner::finish_command(res, close_res)
}


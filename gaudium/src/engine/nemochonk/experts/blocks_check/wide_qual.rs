//! Wide MoE qualification runner (`--nc-direct-check wide-qual`).

use super::common::*;
use super::*;

/// Real-silicon qualification of `experts/wide.rs` (`WideMoeSchedule`) for BOTH
/// real Nano Block 3 (512 experts) and real Flash Block 3 (512 experts, 2.625 GiB split pool),
/// across ALL widths `T = 1, 4, 8, 32, 37 (@row 17), 256, 1,024` plus mixed `[37] == [1x37]`,
/// for BOTH B1 (`BankStorage::HbmDoubleBuffer` on `open_compact_mme_reports`) and B2
/// (`BankStorage::SramBDoubleBuffer` on `open_compact_mme_sram_b` `26d0a54a`).
///
/// Invoked via:
/// - `--nc-direct-check wide-qual:<flash_dir>:<ref_root>[:<bit_ref_file>] <kernels> <nano_dir> <H6>` (B1)
/// - `--nc-direct-check wide-qual-sram-b:<flash_dir>:<ref_root>[:<bit_ref_file>] <kernels> <nano_dir> <H6>` (B2)
pub fn run_wide_qual(
    kernels_dir: &Path,
    nano_dir: &Path,
    args_spec: &str,
    h6_path: &Path,
    use_sram_b: bool,
) -> Result<(), String> {
    let parts: Vec<&str> = args_spec.split(':').collect();
    if parts.len() < 2 || parts.len() > 3 {
        return Err(format!(
            "wide-qual expects <flash_dir>:<ref_root>[:<bit_ref_file>], got '{args_spec}'"
        ));
    }
    let flash_dir = Path::new(parts[0]);
    let ref_root = Path::new(parts[1]);
    let ref_file = parts.get(2).filter(|s| !s.is_empty()).map(std::path::PathBuf::from);
    let mode_tag = if use_sram_b { "B2-SRAM-B (26d0a54a)" } else { "B1-HBM-DB (dca3b856)" };
    let _grant = direct_owner::acquire(None)?;
    let live = LiveReporter::for_active_device(nano_dir);
    live.set_phase("loading", &format!("nc-direct-check wide-qual {mode_tag}"));

    let h6_bytes = direct_load::load_h6(h6_path).map_err(|e| e.to_string())?;
    let texts = TableTexts::load(&DEFS, kernels_dir).map_err(|e| e.to_string())?;

    // 7.6 GiB arena holds full 512-expert Flash Block 3 (~5.85 GiB) + T=1..1024 HBM bank
    // scratch (~0.55 GiB) + T=1024 input/output streams (~0.11 GiB), reused sequentially for Nano then Flash.
    let arena_bytes: u64 = 7800 << 20;
    let config = direct_owner::routed_config(arena_bytes + routes::SETUP, 0)?;
    let mut session = if use_sram_b {
        routes::opened(DagSession::open_compact_mme_sram_b(config).map_err(|e| format!("open compact SRAM-B session: {e}"))?)
            .map_err(|e| format!("routes::opened(SRAM-B): {e}"))?
    } else {
        routes::opened(DagSession::open_compact_mme_reports(config).map_err(|e| format!("open compact reports session: {e}"))?)
            .map_err(|e| format!("routes::opened(reports): {e}"))?
    };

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
        let sram_buf = if use_sram_b {
            let avail = session.sram_remaining() & !4095;
            let take = avail.min(46 << 20);
            if take < (42 << 20) {
                return Err(format!("insufficient SRAM for B2: {take} B < 42 MiB"));
            }
            Some(
                session
                    .alloc_sram_aligned(take, 4096)
                    .map_err(|e| format!("alloc {take} B SRAM: {e}"))?,
            )
        } else {
            None
        };
        let storage = match sram_buf {
            Some(sb) => BankStorage::SramBDoubleBuffer { sram_arena: sb.span() },
            None => BankStorage::HbmDoubleBuffer,
        };

        let b1_expected: Option<HashMap<String, Vec<u16>>> = if use_sram_b {
            match &ref_file {
                Some(p) if p.is_file() => Some(load_bit_records(p)?),
                _ => None,
            }
        } else {
            None
        };
        let mut saved_records: Vec<(String, Vec<u16>)> = Vec::new();

        let nano_ref = ref_root.join("nano").join("capital");
        let nano_chat = ref_root.join("nano").join("chat_sys_high");
        let flash_ref = ref_root.join("flash").join("capital");
        let flash_chat = ref_root.join("flash").join("chat_sys_high");

        println!("\n================================================================================");
        println!("=== NemoChonk Step 2 Wide MoE Real-Silicon Qualification: {mode_tag} ===");
        println!("================================================================================");

        for (tag, model_dir, cap_ref, extra_ref, n_moe_layers) in [
            ("nano", nano_dir, nano_ref.as_path(), nano_chat.as_path(), 28usize),
            ("flash", flash_dir, flash_ref.as_path(), flash_chat.as_path(), 36usize),
        ] {
            live.set_phase("verify", &format!("wide-qual {mode_tag} {tag} Block 3"));
            let spec = NemoChonkSpec::from_dir(model_dir)
                .map_err(|e| format!("{tag} NemoChonkSpec: {e}"))?;
            let store = SafetensorsStore::open(model_dir)
                .map_err(|e| format!("{tag} SafetensorsStore: {e}"))?;
            let b3 = &spec.blocks[3];
            let cfg = MoeBlockConfig::from_block(&spec, b3)?;
            let w_plan = MoeWeightsPlan::from_block(&spec, b3)?;

            let mut bump = Bump::new(buf);
            let t_load = Instant::now();
            let s_mw = bump.alloc(w_plan.total_bytes)?;
            let scales_normal = upload_moe_block_weights_checked(
                &mut session,
                buf,
                bump.offset(s_mw),
                &w_plan,
                b3,
                &store,
            )?;
            let mw = w_plan.bind(s_mw)?;
            println!(
                "\n[{tag}] Loaded Block 3 ({} MXFP4 experts + dense, {:.2} MiB HBM, scales_normal={scales_normal:?}) in {:.2} s",
                cfg.num_experts,
                w_plan.total_bytes as f64 / (1024.0 * 1024.0),
                t_load.elapsed().as_secs_f64()
            );

            let d = cfg.dim;
            let s = cfg.num_streams;
            let row_elems = (d as usize) * (s as usize);
            let row_bytes = row_elems * 2;
            let max_t = 1024u32;

            // Compute worst-case scratch across T=1..=1024 (B1 & B2).
            let mut max_sc_bytes = 0u64;
            for &t in &[1u32, 4, 8, 32, 37, 256, 1024] {
                max_sc_bytes = max_sc_bytes.max(
                    WideMoeScratchLayout::plan(&cfg, t, storage.wants_sram())?.total_bytes,
                );
            }
            let s_bi_all = bump.alloc(u64::from(max_t) * row_bytes as u64)?;
            let s_mx_all = bump.alloc(u64::from(max_t) * u64::from(d) * 2)?;
            let s_pm_all = bump.alloc(u64::from(max_t) * row_bytes as u64)?;
            let s_out_all = bump.alloc(u64::from(max_t) * row_bytes as u64)?;
            let s_sc = bump.alloc(max_sc_bytes)?;

            // Upload Block 3 mixer write/retention logits to compute exact `r_post_mixer` on card!
            let mixer_wr = &b3.residual.writes[0];
            let s_mwl = bump.alloc(u64::from(s) * 4)?;
            let s_mrl = bump.alloc(u64::from(s) * 4)?;
            upload_spec_f32_vec(&mut session, buf, &bump, s_mwl, &store, &mixer_wr.write_logit)?;
            upload_spec_f32_vec(&mut session, buf, &bump, s_mrl, &store, &mixer_wr.retention_logit)?;

            // Build pool of REAL scattered token rows from N1's CPU reference dumps:
            // row 0 = capital decode_00 (verified against N1 ref `decode_00_block_03_streams_out.npy`),
            // rows 1..N = real prefill rows from capital + chat_sys_high (up to 39 distinct real tokens!),
            // then tiled cleanly across 1024 rows with tiny per-cycle deterministic input variety.
            let dec0_bi_f32 = read_npy_f32(&cap_ref.join("decode_00_block_02_streams_out.npy"))?;
            let dec0_mx_f32 = read_npy_f32(&cap_ref.join("decode_00_block_03_mixer_out.npy"))?;
            let dec0_ref_out = read_npy_f32(&cap_ref.join("decode_00_block_03_streams_out.npy"))?;
            let dec0_ref_ids = read_npy_i32(&cap_ref.join("decode_00_block_03_router_indices.npy"))?;

            let mut pool_bi: Vec<Vec<u8>> = vec![f32_to_bf16_bytes(&dec0_bi_f32)];
            let mut pool_mx: Vec<Vec<u8>> = vec![f32_to_bf16_bytes(&dec0_mx_f32)];
            for src_dir in [cap_ref, extra_ref] {
                let p_bi = src_dir.join("prefill_block_02_streams_out.npy");
                let p_mx = src_dir.join("prefill_block_03_mixer_out.npy");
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
            println!(
                "[{tag}] Loaded {} real scattered token rows (decode_00 target router_ids={dec0_ref_ids:?})",
                pool_bi.len()
            );

            // Helper: upload `t` rows with `target_row` holding exact `pool[0]` (decode_00) and
            // other rows holding real scattered tokens `pool[1..]`, compute exact `r_post_mixer`,
            // prepare + verify + run `emit_shortcut_moe_wide`, return `(all_out_u16, single_us, streamed_us, plan)`.
            let mut run_width = |t: u32, target_row: usize, do_bench: bool| -> Result<(Vec<u16>, f64, f64, crate::engine::nemochonk::experts::wide::WidePlan), String> {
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

                // Compute exact `r_post_mixer` on card via `NcWresWrite`.
                run_one_dag(&mut session, |b| {
                    let launcher = SessionLauncher { binder: b, kernels: &kernels };
                    let mut nodes = Vec::new();
                    let _ = emit_wres_write(
                        &launcher, d, s, t, cfg.max_forget, s_bi, s_mx, s_mwl, s_mrl, s_pm, &[], &mut nodes,
                    )?;
                    Ok(nodes)
                })?;

                let sched = WideMoeSchedule::new(
                    &cfg,
                    s_sc,
                    &mut routes,
                    t,
                    WideMoeOptions { storage, scales_normal },
                )?;
                let mut dags = Vec::with_capacity(sched.program_count());
                for pi in 0..sched.program_count() {
                    let dag = session
                        .prepare_tiled_mixed_pipeline(|b| {
                            let launcher = SessionLauncher { binder: b, kernels: &kernels };
                            sched
                                .emit_program(pi, &launcher, &cfg, &mw, s_bi, s_pm, s_out)
                                .map_err(|e| -> Box<dyn std::error::Error> { e.into() })
                        })
                        .map_err(|e| {
                            format!("{tag} T={t} p={pi}/{} prepare_tiled_mixed_pipeline: {e}", sched.program_count())
                        });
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
                        return Err(format!("{tag} T={t} p={pi} verify_program: {e}"));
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
                Ok((got, single_us, stream_us, sched.plan))
            };

            println!("  Width  | Bank | Waves W  S  | Single us | Stream us | us/tok | Routed HBM GB/s (%peak) | {n_moe_layers}L ms (str) | Bit-Identity / Ref");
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
                let (all_out, single_us, stream_us, plan) = run_width(t, target_row, do_bench)?;
                let target_slice = all_out[target_row * row_elems..(target_row + 1) * row_elems].to_vec();
                let bank_tag = if plan.bank_in_sram { "SRAM" } else { "HBM " };

                // Approximate lower-bound routed MXFP4 bytes read (unique experts * (w1+w2) packed bytes;
                // at T=1..8 ~min(10*T, 512) unique experts, at T>=256 ~all 512).
                let est_u = if t == 1 {
                    10u64
                } else if t == 4 {
                    36
                } else if t == 8 {
                    68
                } else if t == 32 {
                    210
                } else if t == 256 {
                    440
                } else {
                    512
                };
                let expert_packed_bytes = w_plan.w1_extents.expert_code_bytes()
                    + w_plan.w1_extents.expert_scale_bytes()
                    + w_plan.w2_extents.expert_code_bytes()
                    + w_plan.w2_extents.expert_scale_bytes();
                let dense_bytes = w_plan.total_bytes
                    - (w_plan.w1_extents.total_bytes + w_plan.w2_extents.total_bytes);
                let hbm_bytes = est_u * expert_packed_bytes + dense_bytes;
                let gbps = if stream_us > 0.0 {
                    hbm_bytes as f64 / (stream_us * 1e3)
                } else {
                    0.0
                };
                let pct = 100.0 * gbps / GAUDI2_PEAK_HBM_GBPS;

                let status = if t == 1 {
                    let st = compare_bf16_vs_f32(&target_slice, &dec0_ref_out)?;
                    if st.nans != 0 || st.cos < 0.9995 {
                        return Err(format!(
                            "{tag} T=1 vs N1 CPU ref FAILED: cos={:.6} rel={:.5} nans={}",
                            st.cos, st.rel_l2, st.nans
                        ));
                    }
                    base_row0 = target_slice.clone();
                    if !use_sram_b {
                        saved_records.push((format!("{tag}:T1"), target_slice.clone()));
                    } else if let Some(exp) = b1_expected.as_ref().and_then(|m| m.get(&format!("{tag}:T1"))) {
                        let d_b12 = target_slice.iter().zip(exp).filter(|(a, b)| a != b).count();
                        if d_b12 != 0 {
                            return Err(format!("{tag} T=1 B1 vs B2 bit mismatch: {d_b12} diffs!"));
                        }
                    }
                    format!("ref cos={:.6} rel={:.5} nans=0", st.cos, st.rel_l2)
                } else {
                    let diffs = target_slice.iter().zip(&base_row0).filter(|(a, b)| a != b).count();
                    if diffs != 0 {
                        return Err(format!(
                            "{tag} T={t}@{target_row} bit-identity FAILED vs T=1: {diffs}/{row_elems} diffs!"
                        ));
                    }
                    if t == 37 {
                        got_t37_all = all_out.clone();
                        if !use_sram_b {
                            saved_records.push((format!("{tag}:T37"), all_out));
                        } else if let Some(exp) = b1_expected.as_ref().and_then(|m| m.get(&format!("{tag}:T37"))) {
                            let d_b12 = got_t37_all.iter().zip(exp).filter(|(a, b)| a != b).count();
                            if d_b12 != 0 {
                                return Err(format!("{tag} T=37 B1 vs B2 bit mismatch: {d_b12} diffs!"));
                            }
                        }
                    } else if t == 1024 {
                        if !use_sram_b {
                            saved_records.push((format!("{tag}:T1024_r0"), target_slice.clone()));
                        } else if let Some(exp) = b1_expected.as_ref().and_then(|m| m.get(&format!("{tag}:T1024_r0"))) {
                            let d_b12 = target_slice.iter().zip(exp).filter(|(a, b)| a != b).count();
                            if d_b12 != 0 {
                                return Err(format!("{tag} T=1024 B1 vs B2 bit mismatch: {d_b12} diffs!"));
                            }
                        }
                    }
                    format!("0/{row_elems} diffs vs T=1 [PASS]")
                };

                if do_bench {
                    println!(
                        "  T={t:<4} | {bank_tag} | {nw:3} {w:2} {sw:2} | {single_us:9.1} | {stream_us:9.1} | {ut:6.2} | {gbps:7.1} GB/s ({pct:4.1}%)   | {all_ms:7.2} ms  | {status}",
                        nw = plan.n_waves,
                        w = plan.w_exp,
                        sw = plan.s_wave,
                        ut = stream_us / f64::from(t),
                        all_ms = stream_us * (n_moe_layers as f64) / 1000.0,
                    );
                } else {
                    println!(
                        "  T={t:<4} | {bank_tag} | {nw:3} {w:2} {sw:2} |      -    |      -    |    -   |           -             |      -      | {status}",
                        nw = plan.n_waves,
                        w = plan.w_exp,
                        sw = plan.s_wave,
                    );
                }
            }

            // Mixed-tile proof: run ALL 37 individual rows at T=1 (one by one) and require 0 differing
            // bits against EVERY single element of the batched T=37 output (`37 * row_elems` BF16 values)!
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
            let sched_t1 = WideMoeSchedule::new(
                &cfg,
                s_sc,
                &mut routes,
                1,
                WideMoeOptions { storage, scales_normal },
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
                    "  [PASS] {tag} mixed-tile [1x37] == [37]: 0/{} differing bits across all 37 real rows!",
                    37 * row_elems
                );
                Ok(())
            })();
            let mut r1 = Ok(());
            for d_sub in dags_t1 {
                if let Err(e) = session.release(d_sub) {
                    r1 = Err(format!("release t1: {e}"));
                }
            }
            let r2 = session.release(dag_pm1).map_err(|e| format!("release pm1: {e}"));
            mix_res?;
            r1?;
            r2?;
        }

        if !use_sram_b {
            if let Some(p) = &ref_file {
                save_bit_records(p, &saved_records)?;
                println!("\n[B1] Saved {} exact bit-reference records to {}", saved_records.len(), p.display());
            }
        } else if b1_expected.is_some() {
            println!("\n[PASS] B1 (HbmDoubleBuffer dca3b856) == B2 (SramBDoubleBuffer 26d0a54a): 0 DIFFERING BITS on BOTH real Nano & real Flash!");
        }
        Ok(())
    })();

    live.set_phase("closing", "draining and closing wide-qual session");
    let _looked = reports::last_look(&mut session);
    let close_res = session.close().map_err(|e| format!("close session: {e}"));
    direct_owner::finish_command(res, close_res)
}


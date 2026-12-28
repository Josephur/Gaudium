//! Wide V2 FP8-143 diagnostic runner (`--nc-direct-check wide-v2-diag`).

use super::common::*;
use super::*;

/// Apples-to-apples real-silicon gap diagnostic comparing V2's exact bench program against our
/// integrated `WideMoeSchedule` on the SAME card, SAME Flash blocks (`blk 30` & `blk 03`),
/// SAME real `chat_sys_high` picks, and SAME process (`open_compact_mme_reports`), producing an
/// additive "V2 has / we add" breakdown + `run_window_timeline` + Deq-vs-MME overlap check.
///
/// Invoked via `--nc-direct-check wide-v2-diag:<flash_dir>:<ref_root> <kernels_dir> <nano_dir> <h6_path>`.
pub fn run_wide_v2_diag(
    kernels_dir: &Path,
    nano_dir: &Path,
    args_spec: &str,
    h6_path: &Path,
) -> Result<(), String> {
    use crate::engine::w4::v2_w2_chunks_shift;

    let parts: Vec<&str> = args_spec.split(':').collect();
    if parts.len() != 2 {
        return Err(format!("wide-v2-diag expects <flash_dir>:<ref_root>, got '{args_spec}'"));
    }
    let flash_dir = Path::new(parts[0]);
    let ref_root = Path::new(parts[1]);
    let _grant = direct_owner::acquire(None)?;
    let live_rep = LiveReporter::for_active_device(nano_dir);
    live_rep.set_phase("loading", "nc-direct-check wide-v2-diag");

    let h6_bytes = direct_load::load_h6(h6_path).map_err(|e| e.to_string())?;
    let texts = TableTexts::load(&DEFS, kernels_dir).map_err(|e| e.to_string())?;

    let arena_bytes: u64 = 9600 << 20;
    let config = direct_owner::routed_config(arena_bytes + routes::SETUP, 0)?;
    let mut session = routes::opened(DagSession::open_compact_mme_reports(config).map_err(|e| format!("open compact reports: {e}"))?)
        .map_err(|e| format!("routes::opened(reports): {e}"))?;

    let res = (|| -> Result<(), String> {
        session.set_mme_report_limit(MME_REPORT_LIMIT).map_err(|e| format!("{e}"))?;
        session.set_mme_completion_reports(true).map_err(|e| format!("{e}"))?;
        session
            .install_h6(&Coefficients::verify(H6_VERSION, &h6_bytes).map_err(|e| format!("{e}"))?)
            .map_err(|e| format!("{e}"))?;
        let kernels = texts.stage(&mut session).map_err(|e| e.to_string())?;
        let buf = session.alloc_hbm_aligned(9200 << 20, 4096).map_err(|e| format!("alloc HBM: {e}"))?;
        let sram_buf = session.alloc_sram_aligned(46 << 20, 4096).map_err(|e| format!("alloc SRAM: {e}"))?;
        let sram_arena = sram_buf.span();

        let spec = NemoChonkSpec::from_dir(flash_dir).map_err(|e| format!("spec: {e}"))?;
        let store = SafetensorsStore::open(flash_dir).map_err(|e| format!("store: {e}"))?;
        let flash_chat = ref_root.join("flash").join("chat_sys_high");

        println!("\n================================================================================");
        println!("=== WideMoeSchedule V2 Pass 4b Stage Breakdown & Overlap Diagnostic ===");
        println!("================================================================================");

        let time_seq = |sess: &mut DagSession, refs: &[&PreparedDag], t: u32| -> Result<(f64, f64, usize, usize), String> {
            let (w_s, i_s, sh, lg) = if t <= 8 { (3, 12, 6, 30) } else { (1, 4, 2, 6) };
            let single_us = time_single_seq_us(sess, refs, w_s, i_s)?;
            let stream_us = time_streamed_seq_delta_us(sess, refs, sh, lg)?;
            let tl = sess.run_window_timeline(refs).map_err(|e| format!("timeline: {e}"))?;
            let n_win = tl.windows.len();
            let n_disp: usize = tl.windows.iter().map(|w| w.dispatches.len()).sum();
            Ok((single_us, stream_us, n_win, n_disp))
        };

        for &(tag, blk_idx) in &[("flash-blk30", 30usize), ("flash-blk03", 3usize)] {
            live_rep.set_phase("diag", tag);
            let blk = &spec.blocks[blk_idx];
            let cfg = MoeBlockConfig::from_block(&spec, blk)?;
            let base_plan = MoeWeightsPlan::from_block(&spec, blk)?;
            let scan = scan_moe_live_weights(&base_plan, blk, &store)?;
            let v2_plan = V2Fp8WeightsPlan::from_scan(&base_plan, &scan)?;
            let mut bump = Bump::new(buf);
            let s_mw = bump.alloc(v2_plan.total_bytes)?;
            let up = upload_moe_block_weights_v2(&mut session, buf, bump.offset(s_mw), &v2_plan, &scan, blk, &store)?;
            let (mw, v2_sp) = v2_plan.bind(s_mw)?;
            let crate::engine::nemochonk::experts::weights::V2Matrices::Packed {
                w1_codes_lo, w1_codes_hi, w1_dshifts,
                w2_codes_lo, w2_codes_hi, w2_dshifts, w2_blk_meta,
            } = v2_sp.matrices else {
                return Err("unpack diagnostic requires packed matrices".into());
            };

            let d = cfg.dim;
            let s = cfg.num_streams;
            let e_cnt = cfg.num_experts;
            let kr = cfg.top_k;
            let d_lat = cfg.latent_dim;
            let d_exp = cfg.expert_hidden_dim;
            let d_sh = cfg.shared_hidden_dim;
            let nblk1 = d_lat / 32;
            let nblk2 = d_exp / 32;
            let tiles2 = d_lat / 256;
            let ch_shift = v2_w2_chunks_shift(d_exp);
            let n_chunks = 1u32 << ch_shift;
            let row_elems = (d as usize) * (s as usize);
            let row_bytes = row_elems * 2;

            let dec0_ids = read_npy_i32(&flash_chat.join(format!("decode_00_block_{blk_idx:02}_router_indices.npy")))?;
            let dec0_rws = read_npy_f32(&flash_chat.join(format!("decode_00_block_{blk_idx:02}_router_weights.npy")))?;
            let pre_ids = read_npy_i32(&flash_chat.join(format!("prefill_block_{blk_idx:02}_router_indices.npy")))?;
            let pre_rws = read_npy_f32(&flash_chat.join(format!("prefill_block_{blk_idx:02}_router_weights.npy")))?;
            let dec0_bi = read_npy_f32(&flash_chat.join(format!("decode_00_block_{:02}_streams_out.npy", blk_idx - 1)))?;
            let dec0_mx = read_npy_f32(&flash_chat.join(format!("decode_00_block_{blk_idx:02}_mixer_out.npy")))?;
            let pre_bi = read_npy_f32(&flash_chat.join(format!("prefill_block_{:02}_streams_out.npy", blk_idx - 1)))?;
            let pre_mx = read_npy_f32(&flash_chat.join(format!("prefill_block_{blk_idx:02}_mixer_out.npy")))?;
            let t_pre = pre_ids.len() / (kr as usize);

            let mut ids_1024 = Vec::with_capacity(1024 * kr as usize);
            let mut rws_1024 = Vec::with_capacity(1024 * kr as usize);
            for r in 0..1024usize {
                let src_r = r % t_pre;
                let rot = ((r / t_pre) * 17) % (e_cnt as usize);
                for k in 0..kr as usize {
                    ids_1024.push(((pre_ids[src_r * kr as usize + k] as usize + rot) % (e_cnt as usize)) as i32);
                    rws_1024.push(pre_rws[src_r * kr as usize + k]);
                }
            }

            let s_bi_all = bump.alloc(1024 * row_bytes as u64)?;
            let s_mx_all = bump.alloc(1024 * u64::from(d) * 2)?;
            let s_pm_all = bump.alloc(1024 * row_bytes as u64)?;
            let s_out_all = bump.alloc(1024 * row_bytes as u64)?;
            let sc_max = WideMoeScratchLayout::max_bytes_for_v2(&cfg, 1024, false, v2_sp.d_exp_live)?;
            let s_sc = bump.alloc(sc_max)?;
            let mixer_wr = &blk.residual.writes[0];
            let s_mwl = bump.alloc(u64::from(s) * 4)?;
            let s_mrl = bump.alloc(u64::from(s) * 4)?;
            upload_spec_f32_vec(&mut session, buf, &bump, s_mwl, &store, &mixer_wr.write_logit)?;
            upload_spec_f32_vec(&mut session, buf, &bump, s_mrl, &store, &mixer_wr.retention_logit)?;

            println!(
                "\n=== {tag} (blk {blk_idx:02}, d_exp {d_exp} -> live {}, dead {:.1}%, ovf_blks={}) ===",
                v2_sp.d_exp_live,
                scan.dead_fraction() * 100.0,
                up.w2_ovf_blks,
            );

            for &(t, ref ids_slice, ref rws_slice) in &[
                (1u32, dec0_ids[..kr as usize].to_vec(), dec0_rws[..kr as usize].to_vec()),
                (4u32, pre_ids[..4 * kr as usize].to_vec(), pre_rws[..4 * kr as usize].to_vec()),
                (1024u32, ids_1024.clone(), rws_1024.clone()),
            ] {
                let mut bi_buf = Vec::with_capacity((t as usize) * row_bytes);
                let mut mx_buf = Vec::with_capacity((t as usize) * (d as usize) * 2);
                for r in 0..t as usize {
                    if t == 1 {
                        bi_buf.extend_from_slice(&f32_to_bf16_bytes(&dec0_bi));
                        mx_buf.extend_from_slice(&f32_to_bf16_bytes(&dec0_mx));
                    } else {
                        let sr = r % t_pre;
                        bi_buf.extend_from_slice(&f32_to_bf16_bytes(&pre_bi[sr * row_elems..(sr + 1) * row_elems]));
                        mx_buf.extend_from_slice(&f32_to_bf16_bytes(&pre_mx[sr * d as usize..(sr + 1) * d as usize]));
                    }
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
                    let _ = emit_wres_write(&launcher, d, s, t, cfg.max_forget, s_bi, s_mx, s_mwl, s_mrl, s_pm, &[], &mut nodes)?;
                    Ok(nodes)
                })?;

                // 1) Full WideMoeSchedule (integrated N2 Pass 4b)
                let sched = WideMoeSchedule::for_reading(
                    &cfg, s_sc, None, t,
                    WideMoeOptions { storage: BankStorage::SramBDoubleBuffer { sram_arena }, scales_normal: [true, true] },
                    WideMoeBackend::V2Fp8(v2_sp),
                )?;
                let (vp, v2_sc, _) = sched.v2.unwrap();
                let mut n2_dags = Vec::with_capacity(sched.program_count());
                for pi in 0..sched.program_count() {
                    n2_dags.push(sched.prepare_program(&mut session, &kernels, pi, &cfg, &mw, s_bi, s_pm, s_out)?);
                }
                let n2_refs: Vec<&PreparedDag> = n2_dags.iter().collect();
                let (n2_single, n2_stream, n2_win, n2_disp) = time_seq(&mut session, &n2_refs, t)?;
                for d_sub in n2_dags { session.release(d_sub).map_err(|e| format!("{e}"))?; }

                // 2) Individual components on the EXACT same scratch & picks:
                let bind = |sl: SpanSlice| sl.bind(s_sc);
                upload(&mut session, buf, &bump, bind(v2_sc.ids)?, &i32s_to_bytes(ids_slice))?;
                upload(&mut session, buf, &bump, bind(v2_sc.rw_in)?, &f32s_to_bytes(rws_slice))?;

                // 2a) Planner alone (1-pass V2RoutePlan for T<=64; 3-pass V2PlanCount->NcWaveSum->V2PlanPlace for T>64)
                let d_plan = session.prepare(|b| {
                    let l = SessionLauncher { binder: b, kernels: &kernels };
                    let pack_hd = vp.h_shift | (d_lat << 16);
                    if vp.use_3pass_plan {
                        let g = 24u32.min(t);
                        let t_per_g = t.div_ceil(g);
                        let s_per_g = vp.n_slots.div_ceil(g);
                        let hist = bind(v2_sc.hist.unwrap())?;
                        let before = bind(v2_sc.before.unwrap())?;
                        let l0 = l.launch(K::V2PlanCount, &[(bind(v2_sc.ids)?, &[kr, t]), (bind(v2_sc.rw_in)?, &[kr, t]), (hist, &[e_cnt, g]), (bind(v2_sc.rw_sorted)?, &[kr, t])], &[t_per_g], space_1d(g)?)?;
                        let l1 = l.launch(K::NcWaveSum, &[(hist, &[e_cnt, g]), (before, &[e_cnt, g + 1])], &[], space_1d(1)?)?;
                        let l2 = l.launch(K::V2PlanPlace, &[(bind(v2_sc.ids)?, &[kr, t]), (v2_sp.exp_meta, &[4, e_cnt]), (before, &[e_cnt, g + 1]), (bind(v2_sc.row_map)?, &[vp.m_total()]), (bind(v2_sc.slot_map)?, &[4, kr, t]), (bind(v2_sc.slot_meta)?, &[4, vp.n_slots])], &[pack_hd, vp.n_slots, t_per_g | (s_per_g << 16)], space_1d(g)?)?;
                        Ok(vec![
                            Node { op: Operation::Tpc(l0), after: vec![] },
                            Node { op: Operation::Tpc(l1), after: vec![0] },
                            Node { op: Operation::Tpc(l2), after: vec![1] },
                        ])
                    } else {
                        let lp = l.launch(K::V2RoutePlan, &[
                            (bind(v2_sc.ids)?, &[kr, t]), (bind(v2_sc.rw_in)?, &[kr, t]), (v2_sp.exp_meta, &[4, e_cnt]),
                            (bind(v2_sc.row_map)?, &[vp.m_total()]), (bind(v2_sc.slot_map)?, &[4, kr, t]),
                            (bind(v2_sc.rw_sorted)?, &[kr, t]), (bind(v2_sc.slot_meta)?, &[4, vp.n_slots]),
                        ], &[pack_hd, vp.n_slots], space_1d(1)?)?;
                        Ok(vec![Node { op: Operation::Tpc(lp), after: vec![] }])
                    }
                }).map_err(|e| format!("plan alone: {e}"))?;
                let (_, plan_us, _, _) = time_seq(&mut session, &[&d_plan], t)?;
                session.release(d_plan).map_err(|e| format!("{e}"))?;

                // 2b) Deq-W1 & Deq-W2 standalone across all waves of chunk 0 (scaled to n_waves)
                let w_ch0 = vp.c_slots / vp.w_exp;
                let sram_b0 = sram_arena.subspan(0, vp.bank_bytes).map_err(|e| e.to_string())?;
                let sram_b1 = sram_arena.subspan(vp.bank_bytes, vp.bank_bytes).map_err(|e| e.to_string())?;
                let bank_lines = (vp.bank_bytes / 256) as u32;
                let d_deq1 = session.prepare_tiled_windows_reusing(&[sram_b0, sram_b1], |b| {
                    let l = SessionLauncher { binder: b, kernels: &kernels };
                    let mut nodes = Vec::new();
                    let mut prev = [None::<usize>; 2];
                    for wi in 0..w_ch0 {
                        let slot = (wi as usize) & 1;
                        let bank = if slot == 0 { sram_b0 } else { sram_b1 };
                        let ld = l.launch(K::V2DeqFp8W1, &[(w1_codes_lo, &[256, d_lat / 2, v2_sp.w1_tiles_lo]), (w1_codes_hi, &[256, d_lat / 2, v2_sp.w1_tiles_hi]), (w1_dshifts, &[256, nblk1, v2_sp.w1_total_tiles]), (bind(v2_sc.slot_meta)?, &[4, vp.n_slots]), (bank, &[256, bank_lines])], &[wi * vp.w_exp, vp.d_exp_live / 256], space_3d_balanced(vp.d_exp_live / 256, vp.w_exp, nblk1)?)?;
                        let after = prev[slot].into_iter().collect();
                        prev[slot] = Some(nodes.len());
                        nodes.push(Node { op: Operation::Tpc(ld), after });
                    }
                    b.with_tiled_reuse(nodes, &[sram_b0, sram_b1]).map_err(|e| format!("{e:?}").into())
                }).map_err(|e| format!("deq1 alone: {e}"))?;
                let (_, deq1_ch0_us, _, _) = time_seq(&mut session, &[&d_deq1], t)?;
                session.release(d_deq1).map_err(|e| format!("{e}"))?;

                let d_deq2 = session.prepare_tiled_windows_reusing(&[sram_b0, sram_b1], |b| {
                    let l = SessionLauncher { binder: b, kernels: &kernels };
                    let mut nodes = Vec::new();
                    let mut prev = [None::<usize>; 2];
                    let pack_kn = vp.d_exp_live | (ch_shift << 16);
                    let bm_dim0 = nblk2 / 4 + n_chunks;
                    for wi in 0..w_ch0 {
                        let slot = (wi as usize) & 1;
                        let bank = if slot == 0 { sram_b0 } else { sram_b1 };
                        let ld = l.launch(K::V2DeqFp8W2, &[(w2_codes_lo, &[256, v2_sp.w2_pairs_lo, tiles2]), (w2_codes_hi, &[256, v2_sp.w2_pairs_hi, tiles2]), (w2_dshifts, &[256, nblk2, tiles2, e_cnt]), (w2_blk_meta, &[bm_dim0, e_cnt]), (bind(v2_sc.slot_meta)?, &[4, vp.n_slots]), (bank, &[256, bank_lines])], &[wi * vp.w_exp, pack_kn], space_3d_balanced(tiles2, vp.w_exp, n_chunks)?)?;
                        let after = prev[slot].into_iter().collect();
                        prev[slot] = Some(nodes.len());
                        nodes.push(Node { op: Operation::Tpc(ld), after });
                    }
                    b.with_tiled_reuse(nodes, &[sram_b0, sram_b1]).map_err(|e| format!("{e:?}").into())
                }).map_err(|e| format!("deq2 alone: {e}"))?;
                let (_, deq2_ch0_us, _, _) = time_seq(&mut session, &[&d_deq2], t)?;
                session.release(d_deq2).map_err(|e| format!("{e}"))?;
                let wave_scale = f64::from(vp.n_waves) / f64::from(w_ch0);

                // 2c) pre_dense (wres_read + router + down_proj + nc_route)
                let d_pre = session.prepare_tiled_windows(|b| {
                    let l = SessionLauncher { binder: b, kernels: &kernels };
                    let mut nodes = Vec::new();
                    let h_sc = bind(v2_sc.h_shortcut)?;
                    let l_rn = l.launch(K::NcWresReadNorm, &[(s_bi, &[d, s, t]), (mw.shortcut_read_logit, &[s]), (mw.shortcut_norm_w, &[d]), (h_sc, &[d, t])], &[cfg.norm_eps.to_bits()], space_1d(t)?)?;
                    let n_rn = nodes.len(); nodes.push(Node { op: Operation::Tpc(l_rn), after: vec![] });
                    let rops = direct_dense::f32_rows(t, d, e_cnt, BLayout::Nk, [h_sc, mw.gate_w, bind(v2_sc.logits)?]).map_err(|e| format!("{e:?}"))?;
                    let mut n_r = Vec::new();
                    for op in rops { n_r.push(nodes.len()); nodes.push(Node { op, after: vec![n_rn] }); }
                    let _ = emit_bf16_nk_rows(t, d, d_lat, [h_sc, mw.down_proj_w, bind(v2_sc.z_lat)?], &[n_rn], &mut nodes)?;
                    let l_rt = l.launch(K::NcRoute, &[(bind(v2_sc.logits)?, &[e_cnt, t]), (mw.router_biases, &[e_cnt]), (bind(v2_sc.ids)?, &[kr, t]), (bind(v2_sc.rw_in)?, &[kr, t])], &[kr, cfg.routed_scale.to_bits(), cfg.router_flags()], space_1d(t)?)?;
                    nodes.push(Node { op: Operation::Tpc(l_rt), after: n_r });
                    Ok(nodes)
                }).map_err(|e| format!("pre alone: {e}"))?;
                let (_, pre_us, _, _) = time_seq(&mut session, &[&d_pre], t)?;
                session.release(d_pre).map_err(|e| format!("{e}"))?;

                // 2d) post_routed (GaRmsNorm + up_proj)
                let d_up = session.prepare_tiled_windows(|b| {
                    let l = SessionLauncher { binder: b, kernels: &kernels };
                    let mut nodes = Vec::new();
                    let ln = l.launch(K::GaRmsNorm, &[(bind(v2_sc.y_lat)?, &[d_lat, t]), (mw.latent_norm_w, &[d_lat]), (bind(v2_sc.y_lat_norm)?, &[d_lat, t])], &[cfg.norm_eps.to_bits()], space_1d(t)?)?;
                    nodes.push(Node { op: Operation::Tpc(ln), after: vec![] });
                    let _ = emit_bf16_nk_rows(t, d_lat, d, [bind(v2_sc.y_lat_norm)?, mw.up_proj_w, bind(v2_sc.u_routed)?], &[0], &mut nodes)?;
                    Ok(nodes)
                }).map_err(|e| format!("up alone: {e}"))?;
                let (_, up_us, _, _) = time_seq(&mut session, &[&d_up], t)?;
                session.release(d_up).map_err(|e| format!("{e}"))?;

                // 2e) shared expert + wres_write2
                let d_sh_dag = session.prepare_tiled_windows(|b| {
                    let l = SessionLauncher { binder: b, kernels: &kernels };
                    let mut nodes = Vec::new();
                    let l_rn = l.launch(K::NcWresReadNorm, &[(s_pm, &[d, s, t]), (mw.ffn_read_logit, &[s]), (mw.ffn_norm_w, &[d]), (bind(v2_sc.h_shared)?, &[d, t])], &[cfg.norm_eps.to_bits()], space_1d(t)?)?;
                    nodes.push(Node { op: Operation::Tpc(l_rn), after: vec![] });
                    let n1 = emit_bf16_nk_rows(t, d, d_sh, [bind(v2_sc.h_shared)?, mw.shared_w1, bind(v2_sc.sh_h)?], &[0], &mut nodes)?;
                    let l_a = l.launch(K::NcRelu2, &[(bind(v2_sc.sh_h)?, &[d_sh, t]), (bind(v2_sc.sh_a)?, &[d_sh, t])], &[cfg.clamp_scale.to_bits()], space_2d(d_sh / 128, t)?)?;
                    let na = nodes.len(); nodes.push(Node { op: Operation::Tpc(l_a), after: n1 });
                    let n2 = emit_bf16_nk_rows(t, d_sh, d, [bind(v2_sc.sh_a)?, mw.shared_w2, bind(v2_sc.u_shared)?], &[na], &mut nodes)?;
                    let l_wr = l.launch(K::NcWresWrite2, &[(s_pm, &[d, s, t]), (bind(v2_sc.u_routed)?, &[d, t]), (bind(v2_sc.u_shared)?, &[d, t]), (mw.ffn_write_logit, &[s]), (mw.ffn_retention_logit, &[s]), (s_out, &[d, s, t])], &[cfg.max_forget.to_bits()], space_2d(d / 128, t)?)?;
                    nodes.push(Node { op: Operation::Tpc(l_wr), after: n2 });
                    Ok(nodes)
                }).map_err(|e| format!("shared alone: {e}"))?;
                let (_, sh_us, _, _) = time_seq(&mut session, &[&d_sh_dag], t)?;
                session.release(d_sh_dag).map_err(|e| format!("{e}"))?;

                let non_routed = pre_us + up_us + sh_us;
                let routed_core_est = n2_stream - non_routed - plan_us;
                println!("  --- {tag} T={t:<4} (N_slots={} W={} progs={} waves={}) ---", vp.n_slots, vp.w_exp, sched.program_count(), vp.n_waves);
                println!("    N2-integrated  : stream={n2_stream:8.1} us | single={n2_single:8.1} us | win={n2_win} disp={n2_disp}");
                println!("    Planner ({}): {plan_us:7.1} us | deq_w1~={:7.1} us | deq_w2~={:7.1} us | non_routed={non_routed:7.1} us (pre={pre_us:.1} up={up_us:.1} sh={sh_us:.1}) | routed_core~={routed_core_est:8.1} us",
                    if vp.use_3pass_plan { "3-pass 24c" } else { "1-pass 1c " },
                    deq1_ch0_us * wave_scale,
                    deq2_ch0_us * wave_scale,
                );
            }
        }
        Ok(())
    })();

    live_rep.set_phase("closing", "draining and closing wide-v2-diag session");
    let _looked = reports::last_look(&mut session);
    let close_res = session.close().map_err(|e| format!("close session: {e}"));
    direct_owner::finish_command(res, close_res)
}

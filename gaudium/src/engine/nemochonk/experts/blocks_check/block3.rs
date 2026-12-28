//! Block 3 real-card verification and HBM bandwidth benchmark (`T = 1..512`).

use super::bit_identity::step_a_nano_option_a_and_bit_identity;
use super::common::*;
use super::*;

pub(super) fn check_and_bench_block3(
    session: &mut DagSession,
    k: &TableKernels<'_>,
    buf: ResidentBuffer,
    sram: ResidentBuffer,
    spec: &NemoChonkSpec,
    store: &SafetensorsStore,
    ref_dir: &Path,
) -> Result<(), String> {
    let mut bump = Bump::new(buf);
    let b3 = &spec.blocks[3];
    if !matches!(b3.ffn, Some(FfnSpec::ShortcutMoe(_))) {
        return Err(format!("expected Block 3 to be ShortcutMoe, got {:?}", b3.kind));
    }
    let cfg = MoeBlockConfig::from_block(spec, b3)?;
    let w_plan = MoeWeightsPlan::from_block(spec, b3)?;
    let t_load = Instant::now();
    let s_mw = bump.alloc(w_plan.total_bytes)?;
    let [w1_normal, w2_normal] =
        upload_moe_block_weights_checked(session, buf, bump.offset(s_mw), &w_plan, b3, store)?;
    let w1_flag = if w1_normal { MXFP4_FAST_NORMAL_FLAG } else { 0 };
    let w2_flag = if w2_normal { MXFP4_FAST_NORMAL_FLAG } else { 0 };
    let mw = w_plan.bind(s_mw)?;
    println!(
        "Loaded Nano Block 3 ({} MXFP4 experts + dense, {:.2} MiB HBM, scales_normal=[w1={w1_normal}, w2={w2_normal}]) in {:.2} s",
        cfg.num_experts,
        w_plan.total_bytes as f64 / (1024.0 * 1024.0),
        t_load.elapsed().as_secs_f64()
    );

    let d = cfg.dim;
    let s = cfg.num_streams;
    let kr = cfg.top_k as usize;
    let mixer_wr = &b3.residual.writes[0];
    let s_mwl = bump.alloc(u64::from(s) * 4)?;
    let s_mrl = bump.alloc(u64::from(s) * 4)?;
    upload_spec_f32_vec(session, buf, &bump, s_mwl, store, &mixer_wr.write_logit)?;
    upload_spec_f32_vec(session, buf, &bump, s_mrl, store, &mixer_wr.retention_logit)?;

    // Allocate reusable working buffers up to T=1024 (for reference checks, breakdown, and Step A bit-identity).
    let max_t = 1024u32;
    let st_max = u64::from(d) * u64::from(s) * u64::from(max_t) * 2;
    let s_bi_all = bump.alloc(st_max)?;
    let s_mx_all = bump.alloc(u64::from(d) * u64::from(max_t) * 2)?;
    let s_pm_all = bump.alloc(st_max)?;
    let s_out_all = bump.alloc(st_max)?;
    let sc_max = MoeScratchLayout::plan(&cfg, max_t)?;
    let s_sc = bump.alloc(sc_max.total_bytes)?;

    let mut dec0_bi_bytes = Vec::new();
    let mut dec0_pm_bytes = Vec::new();
    let mut dec0_out_t1: Vec<u16> = Vec::new();
    let mut pre_bi_bytes = Vec::new();
    let mut pre_pm_bytes = Vec::new();

    for (tag, prefix, t) in [
        ("decode_00 (T=1)", "decode_00", 1u32),
        ("prefill   (T=6)", "prefill", 6u32),
    ] {
        let ref_bi = read_npy_f32(&ref_dir.join(format!("{prefix}_block_02_streams_out.npy")))?;
        let ref_mx = read_npy_f32(&ref_dir.join(format!("{prefix}_block_03_mixer_out.npy")))?;
        let ref_ids = read_npy_i32(&ref_dir.join(format!("{prefix}_block_03_router_indices.npy")))?;
        let ref_rw = read_npy_f32(&ref_dir.join(format!("{prefix}_block_03_router_weights.npy")))?;
        let ref_routed = read_npy_f32(&ref_dir.join(format!("{prefix}_block_03_routed_out.npy")))?;
        let ref_shared = read_npy_f32(&ref_dir.join(format!("{prefix}_block_03_shared_out.npy")))?;
        let ref_out = read_npy_f32(&ref_dir.join(format!("{prefix}_block_03_streams_out.npy")))?;

        let st_bytes = u64::from(d) * u64::from(s) * u64::from(t) * 2;
        let s_bi = s_bi_all.subspan(0, st_bytes).map_err(|e| e.to_string())?;
        let s_mx = s_mx_all.subspan(0, u64::from(d) * u64::from(t) * 2).map_err(|e| e.to_string())?;
        let s_pm = s_pm_all.subspan(0, st_bytes).map_err(|e| e.to_string())?;
        let s_out = s_out_all.subspan(0, st_bytes).map_err(|e| e.to_string())?;

        let bi_raw = f32_to_bf16_bytes(&ref_bi);
        upload(session, buf, &bump, s_bi, &bi_raw)?;
        upload(session, buf, &bump, s_mx, &f32_to_bf16_bytes(&ref_mx))?;

        let sc_t = MoeScratchLayout::plan(&cfg, t)?;
        run_one_dag(session, |b| {
            let launcher = SessionLauncher { binder: b, kernels: k };
            let mut nodes = Vec::new();
            let n_mwr = emit_wres_write(
                &launcher, d, s, t, cfg.max_forget, s_bi, s_mx, s_mwl, s_mrl, s_pm, &[], &mut nodes,
            )?;
            let _ = emit_shortcut_moe(
                &launcher, &cfg, &mw, s_bi, s_pm, s_out, s_sc, t, &[], &[n_mwr], &mut nodes,
            )?;
            Ok(nodes)
        })?;

        let pm_raw = download(session, buf, &bump, s_pm)?;
        let got_routed = bytes_to_u16s(&download(session, buf, &bump, sc_t.u_routed.bind(s_sc)?)?);
        let got_shared = bytes_to_u16s(&download(session, buf, &bump, sc_t.u_shared.bind(s_sc)?)?);
        let got_out = bytes_to_u16s(&download(session, buf, &bump, s_out)?);
        let got_rw = bytes_to_f32s(&download(session, buf, &bump, sc_t.rw.bind(s_sc)?)?);
        let got_ids: Vec<i32> = if t == 1 {
            // At T=1 nc_route_p writes plan directly: plan[0] = K, entry j is at plan[1 + 4*j].
            let plan = bytes_to_i32s(&download(session, buf, &bump, sc_t.plan.bind(s_sc)?)?);
            (0..kr).map(|j| plan[1 + 4 * j]).collect()
        } else {
            bytes_to_i32s(&download(session, buf, &bump, sc_t.ids.bind(s_sc)?)?)
        };

        // Check router set overlap and per-expert weight max delta across all rows.
        let mut total_matched = 0usize;
        let mut max_rw_diff = 0.0f32;
        for row in 0..(t as usize) {
            let mut rmap: HashMap<i32, f32> = HashMap::new();
            for j in 0..kr {
                rmap.insert(ref_ids[row * kr + j], ref_rw[row * kr + j]);
            }
            for j in 0..kr {
                let id = got_ids[row * kr + j];
                if let Some(&w_ref) = rmap.get(&id) {
                    total_matched += 1;
                    max_rw_diff = max_rw_diff.max((got_rw[row * kr + j] - w_ref).abs());
                }
            }
        }
        let routed_st = compare_bf16_vs_f32(&got_routed, &ref_routed)?;
        let shared_st = compare_bf16_vs_f32(&got_shared, &ref_shared)?;
        let out_st = compare_bf16_vs_f32(&got_out, &ref_out)?;

        if routed_st.nans != 0
            || shared_st.nans != 0
            || out_st.nans != 0
            || routed_st.cos < 0.995
            || shared_st.cos < 0.998
            || out_st.cos < 0.999
        {
            return Err(format!(
                "Block 3 {tag} fidelity failed: experts {total_matched}/{} max_rw={max_rw_diff:.5} routed(cos={:.6}, rel={:.5}, max={:.4}) shared(cos={:.6}, rel={:.5}) streams(cos={:.6}, rel={:.5})",
                (t as usize) * kr,
                routed_st.cos, routed_st.rel_l2, routed_st.max_abs,
                shared_st.cos, shared_st.rel_l2, out_st.cos, out_st.rel_l2
            ));
        }
        println!(
            "[PASS] Nano Block 3 {tag}: experts={total_matched}/{} (max_rw_diff={max_rw_diff:.5}), routed cos={:.6} rel={:.5}, shared cos={:.6} rel={:.5}, streams_out cos={:.7} rel={:.5}",
            (t as usize) * kr,
            routed_st.cos, routed_st.rel_l2, shared_st.cos, shared_st.rel_l2, out_st.cos, out_st.rel_l2
        );

        if t == 1 {
            dec0_bi_bytes = bi_raw;
            dec0_pm_bytes = pm_raw;
            dec0_out_t1 = got_out;
        } else {
            pre_bi_bytes = bi_raw;
            pre_pm_bytes = pm_raw;
        }
    }

    // Batch / Draft / Tile row-0 bit-identity check across T = 4, 6, 64!
    let row_bytes = (d * s * 2) as usize;
    for t in [4u32, 6u32, 64u32] {
        let mut bi_mix = Vec::with_capacity(row_bytes * t as usize);
        let mut pm_mix = Vec::with_capacity(row_bytes * t as usize);
        bi_mix.extend_from_slice(&dec0_bi_bytes);
        pm_mix.extend_from_slice(&dec0_pm_bytes);
        for r in 1..(t as usize) {
            let src_row = (r - 1) % 6;
            bi_mix.extend_from_slice(&pre_bi_bytes[src_row * row_bytes..(src_row + 1) * row_bytes]);
            pm_mix.extend_from_slice(&pre_pm_bytes[src_row * row_bytes..(src_row + 1) * row_bytes]);
        }
        let st_bytes = (row_bytes * t as usize) as u64;
        let s_bi = s_bi_all.subspan(0, st_bytes).map_err(|e| e.to_string())?;
        let s_pm = s_pm_all.subspan(0, st_bytes).map_err(|e| e.to_string())?;
        let s_out = s_out_all.subspan(0, st_bytes).map_err(|e| e.to_string())?;
        upload(session, buf, &bump, s_bi, &bi_mix)?;
        upload(session, buf, &bump, s_pm, &pm_mix)?;
        run_one_dag(session, |b| {
            let launcher = SessionLauncher { binder: b, kernels: k };
            let mut nodes = Vec::new();
            let _ = emit_shortcut_moe(
                &launcher, &cfg, &mw, s_bi, s_pm, s_out, s_sc, t, &[], &[], &mut nodes,
            )?;
            Ok(nodes)
        })?;
        let got_row0 = bytes_to_u16s(
            &download(session, buf, &bump, s_out.subspan(0, row_bytes as u64).map_err(|e| e.to_string())?)?,
        );
        if got_row0 != dec0_out_t1 {
            return Err(format!("Block 3 MoE row 0 differs between T=1 and T={t}!"));
        }
    }
    println!("[PASS] Nano Block 3 MoE row-0 bit-identity: T=1 == T=4 == T=6 == T=64 (0 differing bits)");

    // Full hardware time & HBM-traffic breakdown of real 512-expert Nano Block 3!
    println!("\n=== Real-Card Nano Block 3 (512 MXFP4 Experts) Breakdown & Path A vs Path B ===");
    let w1_exp_bytes = cfg.weights_plan.w1_extents.expert_code_bytes()
        + cfg.weights_plan.w1_extents.expert_scale_bytes();
    let w2_exp_bytes = cfg.weights_plan.w2_extents.expert_code_bytes()
        + cfg.weights_plan.w2_extents.expert_scale_bytes();
    let dense_w_bytes = cfg.weights_plan.gate_w.bytes
        + cfg.weights_plan.down_proj_w.bytes
        + cfg.weights_plan.up_proj_w.bytes
        + cfg.weights_plan.shared_w1.bytes
        + cfg.weights_plan.shared_w2.bytes;

    // Reserve a Path-B unpack buffer for comparing chunked mxfp4_deq_sel + MME BF16 GEMM (up to 32 experts chunk).
    let path_b_chunk_u = 32usize;
    let d_lat = cfg.latent_dim as usize;
    let d_exp = cfg.expert_hidden_dim as usize;
    let s_deq_w1 = bump.alloc((d_exp * d_lat * path_b_chunk_u * 2) as u64)?;
    let s_deq_w2 = bump.alloc((d_lat * d_exp * path_b_chunk_u * 2) as u64)?;
    let s_who_b = bump.alloc((path_b_chunk_u * 4) as u64)?;
    let s_pb_x = bump.alloc((d_lat * 64 * 2) as u64)?;
    let s_pb_h = bump.alloc((d_exp * 64 * 2) as u64)?;
    let s_pb_a = bump.alloc((d_exp * 64 * 2) as u64)?;
    let s_pb_y = bump.alloc((d_lat * 64 * 2) as u64)?;
    let who_init: Vec<i32> = (0..path_b_chunk_u as i32).collect();
    upload(session, buf, &bump, s_who_b, &i32s_to_bytes(&who_init))?;

    for t in [1u32, 4, 8, 64, 256, 512] {
        // Fill T rows with realistic diverse vectors (real prefill/decode rows + deterministic row signs
        // so routing exercises realistic unique-expert cardinality for T=4..512!).
        let mut bi_mix = Vec::with_capacity(row_bytes * t as usize);
        let mut pm_mix = Vec::with_capacity(row_bytes * t as usize);
        for r in 0..(t as usize) {
            let src = if r == 0 {
                &dec0_bi_bytes[..]
            } else {
                let s_idx = (r - 1) % 6;
                &pre_bi_bytes[s_idx * row_bytes..(s_idx + 1) * row_bytes]
            };
            let src_pm = if r == 0 {
                &dec0_pm_bytes[..]
            } else {
                let s_idx = (r - 1) % 6;
                &pre_pm_bytes[s_idx * row_bytes..(s_idx + 1) * row_bytes]
            };
            if r < 7 {
                bi_mix.extend_from_slice(src);
                pm_mix.extend_from_slice(src_pm);
            } else {
                // Rotate channels per row so router sees distinct realistic hidden directions.
                let rot = ((r * 37) % (d as usize)) * 2;
                for si in 0..(s as usize) {
                    let sb = si * (d as usize) * 2;
                    let sl = &src[sb..sb + (d as usize) * 2];
                    bi_mix.extend_from_slice(&sl[rot..]);
                    bi_mix.extend_from_slice(&sl[..rot]);
                    let slp = &src_pm[sb..sb + (d as usize) * 2];
                    pm_mix.extend_from_slice(&slp[rot..]);
                    pm_mix.extend_from_slice(&slp[..rot]);
                }
            }
        }
        let st_bytes = (row_bytes * t as usize) as u64;
        let s_bi = s_bi_all.subspan(0, st_bytes).map_err(|e| e.to_string())?;
        let s_pm = s_pm_all.subspan(0, st_bytes).map_err(|e| e.to_string())?;
        let s_out = s_out_all.subspan(0, st_bytes).map_err(|e| e.to_string())?;
        upload(session, buf, &bump, s_bi, &bi_mix)?;
        upload(session, buf, &bump, s_pm, &pm_mix)?;

        // Run once to populate scratch + discover actual active unique expert count U = plan[0].
        let sc_t = MoeScratchLayout::plan(&cfg, t)?;
        let full_us = time_one_dag_us(session, |b| {
            let launcher = SessionLauncher { binder: b, kernels: k };
            let mut nodes = Vec::new();
            let _ = emit_shortcut_moe(
                &launcher, &cfg, &mw, s_bi, s_pm, s_out, s_sc, t, &[], &[], &mut nodes,
            )?;
            Ok(nodes)
        })?;
        let plan_hdr = bytes_to_i32s(
            &download(session, buf, &bump, sc_t.plan.bind(s_sc)?.subspan(0, 4).map_err(|e| e.to_string())?)?,
        );
        let unique_e = (plan_hdr[0] as u64).clamp(1, u64::from(cfg.num_experts));

        // Time each stage individually (reusing the populated scratch tensors!).
        let h_sc = sc_t.h_shortcut.bind(s_sc)?;
        let lg = sc_t.logits.bind(s_sc)?;
        let ids = sc_t.ids.bind(s_sc)?;
        let rw = sc_t.rw.bind(s_sc)?;
        let pl = sc_t.plan.bind(s_sc)?;
        let zl = sc_t.z_lat.bind(s_sc)?;
        let act = sc_t.act.bind(s_sc)?;
        let y_exp = sc_t.y_exp.bind(s_sc)?;
        let y_lat = sc_t.y_lat.bind(s_sc)?;
        let y_ln = sc_t.y_lat_norm.bind(s_sc)?;
        let u_rt = sc_t.u_routed.bind(s_sc)?;
        let h_sh = sc_t.h_shared.bind(s_sc)?;
        let sh_h = sc_t.sh_h.bind(s_sc)?;
        let sh_a = sc_t.sh_a.bind(s_sc)?;
        let u_sh = sc_t.u_shared.bind(s_sc)?;

        let e_u32 = cfg.num_experts;
        let kr_u32 = cfg.top_k;
        let kt_u32 = kr_u32 * t;
        let nt1 = cfg.expert_hidden_dim / 256;
        let nt2 = cfg.latent_dim / 256;
        let max_u = kt_u32.min(e_u32);
        let m1 = mv_stride_m(nt1, max_u);
        let m2 = mv_stride_m(nt2, max_u);

        let us_sc_rn = time_one_dag_us(session, |b| {
            let launcher = SessionLauncher { binder: b, kernels: k };
            let mut nodes = Vec::new();
            let _ = emit_wres_read_norm(
                &launcher, d, s, t, cfg.norm_eps, s_bi, mw.shortcut_read_logit, mw.shortcut_norm_w, h_sc, &[], &mut nodes,
            )?;
            Ok(nodes)
        })?;
        let us_router_mm = time_one_dag_us(session, |b| {
            let _ = b;
            let ops = direct_dense::f32_rows(t, d, e_u32, g2cf_mme_desc::BLayout::Nk, [h_sc, mw.gate_w, lg])
                .map_err(|e| format!("{e:?}"))?;
            Ok(ops.into_iter().map(|op| Node { op, after: vec![] }).collect())
        })?;
        let us_route_plan = time_one_dag_us(session, |b| {
            let launcher = SessionLauncher { binder: b, kernels: k };
            if t == 1 {
                let l = launcher.launch(
                    K::NcRouteP,
                    &[(lg, &[e_u32, 1]), (mw.router_biases, &[e_u32]), (pl, &[1 + 5 * kt_u32]), (rw, &[kr_u32, 1])],
                    &[kr_u32, cfg.routed_scale.to_bits(), cfg.router_flags()],
                    space_1d(1)?,
                )?;
                Ok(vec![Node { op: Operation::Tpc(l), after: vec![] }])
            } else {
                let l1 = launcher.launch(
                    K::NcRoute,
                    &[(lg, &[e_u32, t]), (mw.router_biases, &[e_u32]), (ids, &[kr_u32, t]), (rw, &[kr_u32, t])],
                    &[kr_u32, cfg.routed_scale.to_bits(), cfg.router_flags()],
                    space_1d(t)?,
                )?;
                let l2 = launcher.launch(
                    K::IkW4Plan,
                    &[(ids, &[kr_u32, t]), (pl, &[1 + 5 * kt_u32])],
                    &[kr_u32, t, e_u32],
                    space_1d(1)?,
                )?;
                Ok(vec![
                    Node { op: Operation::Tpc(l1), after: vec![] },
                    Node { op: Operation::Tpc(l2), after: vec![0] },
                ])
            }
        })?;
        let us_down = time_one_dag_us(session, |_| {
            let mut nodes = Vec::new();
            let _ = emit_bf16_nk_rows(t, d, cfg.latent_dim, [h_sc, mw.down_proj_w, zl], &[], &mut nodes)?;
            Ok(nodes)
        })?;
        let (w1_lo, e1_lo, w1_hi, e1_hi) = split_mxfp4_codes(mw.w1_codes, cfg.weights_plan.w1_extents)?;
        let (w2_lo, e2_lo, w2_hi, e2_hi) = split_mxfp4_codes(mw.w2_codes, cfg.weights_plan.w2_extents)?;
        let us_mv_w1 = time_one_dag_us(session, |b| {
            let launcher = SessionLauncher { binder: b, kernels: k };
            let l = launcher.launch(
                K::Mxfp4MvW1,
                &[
                    (zl, &[cfg.latent_dim, t]),
                    (pl, &[1 + 5 * kt_u32]),
                    (w1_lo, &[256, cfg.latent_dim / 2, nt1, e1_lo]),
                    (w1_hi, &[256, cfg.latent_dim / 2, nt1, e1_hi]),
                    (mw.w1_scales, &[256, cfg.latent_dim / 32, nt1, e_u32]),
                    (act, &[cfg.expert_hidden_dim, kr_u32, t]),
                ],
                &[nt1, m1, kt_u32 | w1_flag, cfg.clamp_scale.to_bits()],
                space_1d(nt1 * m1)?,
            )?;
            Ok(vec![Node { op: Operation::Tpc(l), after: vec![] }])
        })?;
        let us_mv_w2 = time_one_dag_us(session, |b| {
            let launcher = SessionLauncher { binder: b, kernels: k };
            let l = launcher.launch(
                K::Mxfp4MvW2,
                &[
                    (act, &[cfg.expert_hidden_dim, kr_u32, t]),
                    (pl, &[1 + 5 * kt_u32]),
                    (w2_lo, &[256, cfg.expert_hidden_dim / 2, nt2, e2_lo]),
                    (w2_hi, &[256, cfg.expert_hidden_dim / 2, nt2, e2_hi]),
                    (mw.w2_scales, &[256, cfg.expert_hidden_dim / 32, nt2, e_u32]),
                    (y_exp, &[cfg.latent_dim, kr_u32, t]),
                ],
                &[nt2, m2, kt_u32 | w2_flag],
                space_1d(nt2 * m2)?,
            )?;
            Ok(vec![Node { op: Operation::Tpc(l), after: vec![] }])
        })?;
        let us_comb = time_one_dag_us(session, |b| {
            let launcher = SessionLauncher { binder: b, kernels: k };
            let l = launcher.launch(
                K::IkW4Comb,
                &[(y_exp, &[cfg.latent_dim, kr_u32, t]), (rw, &[kr_u32, t]), (y_lat, &[cfg.latent_dim, t])],
                &[kr_u32],
                space_2d(cfg.latent_dim / 128, t)?,
            )?;
            Ok(vec![Node { op: Operation::Tpc(l), after: vec![] }])
        })?;
        let us_lnorm = time_one_dag_us(session, |b| {
            let launcher = SessionLauncher { binder: b, kernels: k };
            let l = launcher.launch(
                K::GaRmsNorm,
                &[(y_lat, &[cfg.latent_dim, t]), (mw.latent_norm_w, &[cfg.latent_dim]), (y_ln, &[cfg.latent_dim, t])],
                &[cfg.norm_eps.to_bits()],
                space_1d(t)?,
            )?;
            Ok(vec![Node { op: Operation::Tpc(l), after: vec![] }])
        })?;
        let us_up = time_one_dag_us(session, |_| {
            let mut nodes = Vec::new();
            let _ = emit_bf16_nk_rows(t, cfg.latent_dim, d, [y_ln, mw.up_proj_w, u_rt], &[], &mut nodes)?;
            Ok(nodes)
        })?;
        let us_shared = time_one_dag_us(session, |b| {
            let launcher = SessionLauncher { binder: b, kernels: k };
            let mut nodes = Vec::new();
            let n0 = emit_wres_read_norm(
                &launcher, d, s, t, cfg.norm_eps, s_pm, mw.ffn_read_logit, mw.ffn_norm_w, h_sh, &[], &mut nodes,
            )?;
            let n1 = emit_bf16_nk_rows(t, d, cfg.shared_hidden_dim, [h_sh, mw.shared_w1, sh_h], &[n0], &mut nodes)?;
            let la = launcher.launch(
                K::NcRelu2,
                &[(sh_h, &[cfg.shared_hidden_dim, t]), (sh_a, &[cfg.shared_hidden_dim, t])],
                &[cfg.clamp_scale.to_bits()],
                space_2d(cfg.shared_hidden_dim / 128, t)?,
            )?;
            let na = nodes.len();
            nodes.push(Node { op: Operation::Tpc(la), after: n1 });
            let _ = emit_bf16_nk_rows(t, cfg.shared_hidden_dim, d, [sh_a, mw.shared_w2, u_sh], &[na], &mut nodes)?;
            Ok(nodes)
        })?;
        let us_write2 = time_one_dag_us(session, |b| {
            let launcher = SessionLauncher { binder: b, kernels: k };
            let l = launcher.launch(
                K::NcWresWrite2,
                &[
                    (s_pm, &[d, s, t]),
                    (u_rt, &[d, t]),
                    (u_sh, &[d, t]),
                    (mw.ffn_write_logit, &[s]),
                    (mw.ffn_retention_logit, &[s]),
                    (s_out, &[d, s, t]),
                ],
                &[cfg.max_forget.to_bits()],
                space_2d(d / 128, t)?,
            )?;
            Ok(vec![Node { op: Operation::Tpc(l), after: vec![] }])
        })?;

        // Active HBM traffic estimate: dense weights + U active MXFP4 w1/w2 + main activation/stream traffic.
        let expert_w_bytes = unique_e * (w1_exp_bytes + w2_exp_bytes);
        let act_bytes = sc_t.total_bytes + 3 * st_bytes;
        let total_hbm_bytes = dense_w_bytes + expert_w_bytes + act_bytes;
        let gbps = (total_hbm_bytes as f64) / (full_us * 1e3);
        let pct_peak = 100.0 * gbps / GAUDI2_PEAK_HBM_GBPS;
        let mv_gbps = (expert_w_bytes as f64) / ((us_mv_w1 + us_mv_w2) * 1e3);

        // Path B prototype estimate on the SAME active U experts: chunked mxfp4_deq_sel + MME BF16 GEMM + nc_relu2.
        let avg_m = ((u64::from(kt_u32) + unique_e - 1) / unique_e).clamp(1, 64) as u32;
        let pb_u = (unique_e as usize).min(path_b_chunk_u) as u32;
        let pb_chunks = (unique_e as f64) / f64::from(pb_u);
        let us_pb_deq = time_one_dag_us(session, |b| {
            let launcher = SessionLauncher { binder: b, kernels: k };
            let l1 = launcher.launch(
                K::Mxfp4DeqSel,
                &[
                    (w1_lo, &[256, cfg.latent_dim / 2, nt1, e1_lo]),
                    (w1_hi, &[256, cfg.latent_dim / 2, nt1, e1_hi]),
                    (mw.w1_scales, &[256, cfg.latent_dim / 32, nt1, e_u32]),
                    (s_who_b.subspan(0, u64::from(pb_u) * 4).map_err(|e| e.to_string())?, &[pb_u]),
                    (s_deq_w1.subspan(0, u64::from(pb_u) * (d_exp * d_lat * 2) as u64).map_err(|e| e.to_string())?, &[cfg.expert_hidden_dim, cfg.latent_dim, pb_u, 1]),
                ],
                &[1 | w1_flag],
                space_3d_balanced(nt1, pb_u, cfg.latent_dim / 32)?,
            )?;
            let l2 = launcher.launch(
                K::Mxfp4DeqSel,
                &[
                    (w2_lo, &[256, cfg.expert_hidden_dim / 2, nt2, e2_lo]),
                    (w2_hi, &[256, cfg.expert_hidden_dim / 2, nt2, e2_hi]),
                    (mw.w2_scales, &[256, cfg.expert_hidden_dim / 32, nt2, e_u32]),
                    (s_who_b.subspan(0, u64::from(pb_u) * 4).map_err(|e| e.to_string())?, &[pb_u]),
                    (s_deq_w2.subspan(0, u64::from(pb_u) * (d_lat * d_exp * 2) as u64).map_err(|e| e.to_string())?, &[cfg.latent_dim, cfg.expert_hidden_dim, pb_u, 1]),
                ],
                &[1 | w2_flag],
                space_3d_balanced(nt2, pb_u, cfg.expert_hidden_dim / 32)?,
            )?;
            Ok(vec![
                Node { op: Operation::Tpc(l1), after: vec![] },
                Node { op: Operation::Tpc(l2), after: vec![0] },
            ])
        })?;
        // Single-expert MME w1 + relu2 + w2 at avg_m rows, scaled by unique_e (upper-bound if serialized, lower-bound of deq+mme when overlapped!).
        let us_pb_1e_mme = time_one_dag_us(session, |b| {
            let launcher = SessionLauncher { binder: b, kernels: k };
            let w1_e = s_deq_w1.subspan(0, (d_exp * d_lat * 2) as u64).map_err(|e| e.to_string())?;
            let w2_e = s_deq_w2.subspan(0, (d_lat * d_exp * 2) as u64).map_err(|e| e.to_string())?;
            let xa = s_pb_x.subspan(0, u64::from(avg_m) * (d_lat * 2) as u64).map_err(|e| e.to_string())?;
            let ha = s_pb_h.subspan(0, u64::from(avg_m) * (d_exp * 2) as u64).map_err(|e| e.to_string())?;
            let aa = s_pb_a.subspan(0, u64::from(avg_m) * (d_exp * 2) as u64).map_err(|e| e.to_string())?;
            let ya = s_pb_y.subspan(0, u64::from(avg_m) * (d_lat * 2) as u64).map_err(|e| e.to_string())?;
            let g1 = Gemm::bf16(
                avg_m,
                cfg.latent_dim,
                cfg.expert_hidden_dim,
                Bf16Matrix::new(xa.address(), xa.bytes(), cfg.latent_dim),
                Bf16Matrix::new(w1_e.address(), w1_e.bytes(), cfg.expert_hidden_dim),
                Bf16Matrix::new(ha.address(), ha.bytes(), cfg.expert_hidden_dim),
            )
            .map_err(|e| format!("pb g1: {e:?}"))?;
            let la = launcher.launch(
                K::NcRelu2,
                &[(ha, &[cfg.expert_hidden_dim, avg_m]), (aa, &[cfg.expert_hidden_dim, avg_m])],
                &[cfg.clamp_scale.to_bits()],
                space_2d(cfg.expert_hidden_dim / 128, avg_m)?,
            )?;
            let g2 = Gemm::bf16(
                avg_m,
                cfg.expert_hidden_dim,
                cfg.latent_dim,
                Bf16Matrix::new(aa.address(), aa.bytes(), cfg.expert_hidden_dim),
                Bf16Matrix::new(w2_e.address(), w2_e.bytes(), cfg.latent_dim),
                Bf16Matrix::new(ya.address(), ya.bytes(), cfg.latent_dim),
            )
            .map_err(|e| format!("pb g2: {e:?}"))?;
            Ok(vec![
                Node { op: Operation::Gemm(g1), after: vec![] },
                Node { op: Operation::Tpc(la), after: vec![0] },
                Node { op: Operation::Gemm(g2), after: vec![1] },
            ])
        })?;
        let pb_deq_total = us_pb_deq * pb_chunks;
        let pb_mme_total = us_pb_1e_mme * (unique_e as f64);

        println!(
            "T={t:<3} (U={unique_e:<3} experts, avg_m={avg_m:<2}): FULL={:7.1} us ({gbps:6.1} GB/s = {pct_peak:4.1}% peak, {:.2} MiB)",
            full_us,
            total_hbm_bytes as f64 / (1024.0 * 1024.0)
        );
        println!(
            "    stages: sc_rn={us_sc_rn:5.1} router={us_router_mm:5.1} route+pl={us_route_plan:5.1} down={us_down:5.1} | mv_w1={us_mv_w1:7.1} mv_w2={us_mv_w2:7.1} (mv={:7.1} us, {mv_gbps:6.1} GB/s) | comb={us_comb:5.1} lnorm={us_lnorm:5.1} up={us_up:5.1} | shared={us_shared:6.1} wr2={us_write2:5.1}",
            us_mv_w1 + us_mv_w2
        );
        println!(
            "    Path A vs B (experts only): PathA(mv_w1+w2)={:7.1} us vs PathB(deq={pb_deq_total:7.1} us, mme={pb_mme_total:7.1} us, max={:7.1} us)",
            us_mv_w1 + us_mv_w2,
            pb_deq_total.max(pb_mme_total)
        );
    }

    // Step A Decision Benchmark (Main's 5:23 PM EST order):
    //   (A1) Option (a) 48 MiB SRAM-B vs HBM double-buffered overlapped deq||MME on real Nano Block 3
    //        at T=1 (U=10) & T=4 (U=40), compared directly against fast 5-op FP8-LUT mxfp4_mv.
    //   (A2) Option (a) 0-bit identity proof across T = 1, 4, 8, 32, 37@row17, 256, 1,024 on real
    //        Nano Block 3 weights, plus exact bit-diff & max BF16 ULP of mxfp4_mv vs Option (a).
    step_a_nano_option_a_and_bit_identity(
        session,
        k,
        buf,
        sram,
        &mut bump,
        &cfg,
        &mw,
        w1_flag,
        w2_flag,
        ref_dir,
        s_bi_all,
        s_pm_all,
        s_out_all,
        s_sc,
        s_deq_w1,
        s_deq_w2,
        &dec0_bi_bytes,
        &dec0_pm_bytes,
        &dec0_out_t1,
        &pre_bi_bytes,
        &pre_pm_bytes,
    )?;

    // Block 3 FP8 Shared Expert (using real Nano layers.5.shared_experts.w{1,2}.qscale_weight!)
    // Reuses the already-uploaded 512 MXFP4 routed experts + dense projections, uploading only the
    // 24 MiB FP8 shared_w1/w2 + scales.
    if let Some(FfnSpec::ShortcutMoe(moe_spec)) = &b3.ffn {
        let cfg_f8 = MoeBlockConfig::from_block_with_precision(spec, b3, DensePrecision::Fp8)?;
        let f8_plan = &cfg_f8.weights_plan;
        let s_sh1 = bump.alloc(f8_plan.shared_w1.bytes)?;
        let s_sh1_sc = bump.alloc(f8_plan.shared_w1_scale.unwrap().bytes)?;
        let s_sh2 = bump.alloc(f8_plan.shared_w2.bytes)?;
        let s_sh2_sc = bump.alloc(f8_plan.shared_w2_scale.unwrap().bytes)?;
        upload_linear_fp8(
            session,
            buf,
            0,
            SpanSlice { offset: bump.offset(s_sh1), bytes: s_sh1.bytes() },
            SpanSlice { offset: bump.offset(s_sh1_sc), bytes: s_sh1_sc.bytes() },
            store,
            &moe_spec.shared_w1,
        )?;
        upload_linear_fp8(
            session,
            buf,
            0,
            SpanSlice { offset: bump.offset(s_sh2), bytes: s_sh2.bytes() },
            SpanSlice { offset: bump.offset(s_sh2_sc), bytes: s_sh2_sc.bytes() },
            store,
            &moe_spec.shared_w2,
        )?;
        let mut mw_f8 = mw;
        mw_f8.shared_w1 = s_sh1;
        mw_f8.shared_w1_scale = Some(s_sh1_sc);
        mw_f8.shared_w2 = s_sh2;
        mw_f8.shared_w2_scale = Some(s_sh2_sc);

        let t6 = 6u32;
        let st6 = u64::from(d) * u64::from(s) * u64::from(t6) * 2;
        let s_bi6 = s_bi_all.subspan(0, st6).map_err(|e| e.to_string())?;
        let s_pm6 = s_pm_all.subspan(0, st6).map_err(|e| e.to_string())?;
        let s_out6 = s_out_all.subspan(0, st6).map_err(|e| e.to_string())?;
        upload(session, buf, &bump, s_bi6, &pre_bi_bytes)?;
        upload(session, buf, &bump, s_pm6, &pre_pm_bytes)?;
        run_one_dag(session, |b| {
            let launcher = SessionLauncher { binder: b, kernels: k };
            let mut nodes = Vec::new();
            let _ = emit_shortcut_moe(
                &launcher, &cfg_f8, &mw_f8, s_bi6, s_pm6, s_out6, s_sc, t6, &[], &[], &mut nodes,
            )?;
            Ok(nodes)
        })?;
        let ref_out6 = read_npy_f32(&ref_dir.join("prefill_block_03_streams_out.npy"))?;
        let got_f8_out6 = bytes_to_u16s(&download(session, buf, &bump, s_out6)?);
        let st_f8 = compare_bf16_vs_f32(&got_f8_out6, &ref_out6)?;
        if st_f8.nans != 0 || st_f8.cos < 0.995 {
            return Err(format!(
                "Block 3 FP8-shared fidelity failed: cos={:.6} rel_l2={:.5} max_abs={:.4} nans={}",
                st_f8.cos, st_f8.rel_l2, st_f8.max_abs, st_f8.nans
            ));
        }
        let t1_bf = time_one_dag_us(session, |b| {
            let launcher = SessionLauncher { binder: b, kernels: k };
            let mut nodes = Vec::new();
            let st1 = u64::from(d) * u64::from(s) * 2;
            let _ = emit_shortcut_moe(
                &launcher,
                &cfg,
                &mw,
                s_bi_all.subspan(0, st1).map_err(|e| e.to_string())?,
                s_pm_all.subspan(0, st1).map_err(|e| e.to_string())?,
                s_out_all.subspan(0, st1).map_err(|e| e.to_string())?,
                s_sc,
                1,
                &[],
                &[],
                &mut nodes,
            )?;
            Ok(nodes)
        })?;
        let t1_f8 = time_one_dag_us(session, |b| {
            let launcher = SessionLauncher { binder: b, kernels: k };
            let mut nodes = Vec::new();
            let st1 = u64::from(d) * u64::from(s) * 2;
            let _ = emit_shortcut_moe(
                &launcher,
                &cfg_f8,
                &mw_f8,
                s_bi_all.subspan(0, st1).map_err(|e| e.to_string())?,
                s_pm_all.subspan(0, st1).map_err(|e| e.to_string())?,
                s_out_all.subspan(0, st1).map_err(|e| e.to_string())?,
                s_sc,
                1,
                &[],
                &[],
                &mut nodes,
            )?;
            Ok(nodes)
        })?;
        println!(
            "[PASS] Nano Block 3 FP8-Shared (T=6, stored qscale_weight): streams_out cos={:.7} rel_l2={:.5} max_abs={:.4} nans=0 | shared 48->24 MiB | full Block 3 T=1: BF16={t1_bf:.1} us vs FP8-shared={t1_f8:.1} us",
            st_f8.cos, st_f8.rel_l2, st_f8.max_abs
        );
    }
    Ok(())
}


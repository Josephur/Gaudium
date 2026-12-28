//! The kernels beside a busy MME, and on the expert weights of a real Nano checkpoint.
use super::*;

/// Runs all compute TPC kernels concurrently with heavy MME BF16 GEMMs across 20 launches and
/// requires 100% bit-identity against the quiet single-engine run.
pub(super) fn check_mme_busy_stress(
    session: &mut DagSession,
    k: &TableKernels<'_>,
    buf: ResidentBuffer,
) -> Result<(), String> {
    let mut bump = Bump::new(buf);
    let mut rng = Rng::new(424242);

    // MME background traffic: [256, 3072] x [3072, 3072]^T BF16 -> [256, 3072] BF16 (4 disjoint outputs for SSA).
    let (mm, mk, mn) = (256u32, 3072u32, 3072u32);
    let s_ma = bump.alloc(u64::from(mm) * u64::from(mk) * 2)?;
    let s_mb = bump.alloc(u64::from(mn) * u64::from(mk) * 2)?;
    let s_mc = [
        bump.alloc(u64::from(mm) * u64::from(mn) * 2)?,
        bump.alloc(u64::from(mm) * u64::from(mn) * 2)?,
        bump.alloc(u64::from(mm) * u64::from(mn) * 2)?,
        bump.alloc(u64::from(mm) * u64::from(mn) * 2)?,
    ];
    let mut ma = vec![0u16; (mm * mk) as usize];
    for v in &mut ma {
        *v = f32_to_bf16_rne(rng.f32_sym(0.25));
    }
    upload(session, buf, &bump, s_ma, &u16s_to_bytes(&ma))?;
    let mut mb = vec![0u16; (mn * mk) as usize];
    for v in &mut mb {
        *v = f32_to_bf16_rne(rng.f32_sym(0.05));
    }
    upload(session, buf, &bump, s_mb, &u16s_to_bytes(&mb))?;

    // TPC workload: mxfp4_deq + nc_route + ik_w4_plan + mxfp4_mv_w1 + mxfp4_mv_w2 + ik_w4_comb + nc_relu2 + nc_wres_write2 + nc_wres_read_norm.
    let (d, h, e_cnt, k_route, t) = (768usize, 1024usize, 16usize, 10usize, 4usize);
    let ext1 = W4Format::MXFP4.tiled_extents(h as u64, d as u64, e_cnt as u64)?;
    let ext2 = W4Format::MXFP4.tiled_extents(d as u64, h as u64, e_cnt as u64)?;
    let wc1: Vec<u8> = (0..ext1.code_bytes).map(|i| ((i * 73 + 11) & 0xFF) as u8).collect();
    let ws1: Vec<u8> = (0..ext1.scale_bytes).map(|i| (120 + (i % 10)) as u8).collect();
    let wc2: Vec<u8> = (0..ext2.code_bytes).map(|i| ((i * 37 + 5) & 0xFF) as u8).collect();
    let ws2: Vec<u8> = (0..ext2.scale_bytes).map(|i| (118 + (i % 10)) as u8).collect();

    let s_wc1 = bump.alloc(ext1.code_bytes)?;
    let s_ws1 = bump.alloc(ext1.scale_bytes)?;
    let s_wc2 = bump.alloc(ext2.code_bytes)?;
    let s_ws2 = bump.alloc(ext2.scale_bytes)?;
    let s_deq = bump.alloc((h * d * 2 * 2) as u64)?; // 2 experts unpacked
    let s_lg = bump.alloc((512 * t * 4) as u64)?;
    let s_bias = bump.alloc((512 * 4) as u64)?;
    let s_rids = bump.alloc((k_route * t * 4) as u64)?;
    let s_rw = bump.alloc((k_route * t * 4) as u64)?;
    // Use valid 0..16 ids for mv_w1/w2 plan
    let s_mv_ids = bump.alloc((k_route * t * 4) as u64)?;
    let s_plan = bump.alloc(((1 + 5 * k_route * t) * 4) as u64)?;
    let s_x = bump.alloc((d * t * 2) as u64)?;
    let s_act = bump.alloc((h * k_route * t * 2) as u64)?;
    let s_y = bump.alloc((d * k_route * t * 4) as u64)?;
    let s_comb = bump.alloc((d * t * 2) as u64)?;
    let s_relu = bump.alloc((d * t * 2) as u64)?;
    let s_st_in = bump.alloc((d * 3 * t * 2) as u64)?;
    let s_st_out = bump.alloc((d * 3 * t * 2) as u64)?;
    let s_wlg = bump.alloc(12)?;
    let s_ret = bump.alloc(12)?;
    let s_rlg = bump.alloc(12)?;
    let s_nw = bump.alloc((d * 2) as u64)?;
    let s_rnorm = bump.alloc((d * t * 2) as u64)?;

    upload(session, buf, &bump, s_wc1, &wc1)?;
    upload(session, buf, &bump, s_ws1, &ws1)?;
    upload(session, buf, &bump, s_wc2, &wc2)?;
    upload(session, buf, &bump, s_ws2, &ws2)?;
    let lg_v: Vec<f32> = (0..512 * t).map(|_| rng.f32_sym(3.0)).collect();
    let bs_v: Vec<f32> = (0..512).map(|_| rng.f32_sym(0.1)).collect();
    let mv_ids_v: Vec<i32> = (0..t).flat_map(|row| (0..k_route).map(move |ki| ((row + ki) % e_cnt) as i32)).collect();
    let x_v: Vec<u16> = (0..d * t).map(|_| f32_to_bf16_rne(rng.f32_sym(0.5))).collect();
    let st_v: Vec<u16> = (0..d * 3 * t).map(|_| f32_to_bf16_rne(rng.f32_sym(0.5))).collect();
    let nw_v: Vec<u16> = (0..d).map(|_| f32_to_bf16_rne(1.0)).collect();
    upload(session, buf, &bump, s_lg, &f32s_to_bytes(&lg_v))?;
    upload(session, buf, &bump, s_bias, &f32s_to_bytes(&bs_v))?;
    upload(session, buf, &bump, s_mv_ids, &i32s_to_bytes(&mv_ids_v))?;
    upload(session, buf, &bump, s_x, &u16s_to_bytes(&x_v))?;
    upload(session, buf, &bump, s_st_in, &u16s_to_bytes(&st_v))?;
    upload(session, buf, &bump, s_wlg, &f32s_to_bytes(&[-0.5, 0.0, 0.5]))?;
    upload(session, buf, &bump, s_ret, &f32s_to_bytes(&[1.0, 2.0, 3.0]))?;
    upload(session, buf, &bump, s_rlg, &f32s_to_bytes(&[-0.2, 0.3, 0.7]))?;
    upload(session, buf, &bump, s_nw, &u16s_to_bytes(&nw_v))?;

    let (s_wc1_lo, e1_lo, s_wc1_hi, e1_hi) = split_mxfp4_codes(s_wc1, ext1)?;
    let (s_wc2_lo, e2_lo, s_wc2_hi, e2_hi) = split_mxfp4_codes(s_wc2, ext2)?;

    let build_stress = |with_mme: bool| {
        move |b: &g2cf_exec::runtime::dag::DagBinder<'_>| -> Result<Vec<Node>, String> {
            let mut nodes = Vec::new();
            let nt1 = (h / 256) as u32;
            let nt2 = (d / 256) as u32;
            let kt = (k_route * t) as u32;
            let l_deq = k
                .launch(
                    b,
                    K::Mxfp4Deq.idx(),
                    &[
                        (s_wc1_lo, &[256, (d / 2) as u32, nt1, e1_lo]),
                        (s_wc1_hi, &[256, (d / 2) as u32, nt1, e1_hi]),
                        (s_ws1, &[256, (d / 32) as u32, nt1, e_cnt as u32]),
                        (s_deq, &[h as u32, d as u32, 2, 1]),
                    ],
                    &[0, 1],
                    space_3d_balanced(nt1, 2, (d / 32) as u32)?,
                )
                .map_err(|e| e.to_string())?;
            let n_deq = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_deq), after: vec![] });

            let l_rt = k
                .launch(
                    b,
                    K::NcRoute.idx(),
                    &[
                        (s_lg, &[512, t as u32]),
                        (s_bias, &[512]),
                        (s_rids, &[k_route as u32, t as u32]),
                        (s_rw, &[k_route as u32, t as u32]),
                    ],
                    &[k_route as u32, 3.16f32.to_bits(), 0],
                    space_1d(t as u32)?,
                )
                .map_err(|e| e.to_string())?;
            let n_rt = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_rt), after: vec![] });

            let l_pl = k
                .launch(
                    b,
                    K::IkW4Plan.idx(),
                    &[(s_mv_ids, &[k_route as u32, t as u32]), (s_plan, &[1 + 5 * kt])],
                    &[k_route as u32, t as u32, e_cnt as u32],
                    space_1d(1)?,
                )
                .map_err(|e| e.to_string())?;
            let n_pl = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_pl), after: vec![] });

            let l_w1 = k
                .launch(
                    b,
                    K::Mxfp4MvW1.idx(),
                    &[
                        (s_x, &[d as u32, t as u32]),
                        (s_plan, &[1 + 5 * kt]),
                        (s_wc1_lo, &[256, (d / 2) as u32, nt1, e1_lo]),
                        (s_wc1_hi, &[256, (d / 2) as u32, nt1, e1_hi]),
                        (s_ws1, &[256, (d / 32) as u32, nt1, e_cnt as u32]),
                        (s_act, &[h as u32, k_route as u32, t as u32]),
                    ],
                    &[nt1, 4, kt, 16.0f32.to_bits()],
                    space_1d(nt1 * 4)?,
                )
                .map_err(|e| e.to_string())?;
            let n_w1 = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_w1), after: vec![n_pl] });

            let l_w2 = k
                .launch(
                    b,
                    K::Mxfp4MvW2.idx(),
                    &[
                        (s_act, &[h as u32, k_route as u32, t as u32]),
                        (s_plan, &[1 + 5 * kt]),
                        (s_wc2_lo, &[256, (h / 2) as u32, nt2, e2_lo]),
                        (s_wc2_hi, &[256, (h / 2) as u32, nt2, e2_hi]),
                        (s_ws2, &[256, (h / 32) as u32, nt2, e_cnt as u32]),
                        (s_y, &[d as u32, k_route as u32, t as u32]),
                    ],
                    &[nt2, 4, kt],
                    space_1d(nt2 * 4)?,
                )
                .map_err(|e| e.to_string())?;
            let n_w2 = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_w2), after: vec![n_w1] });

            let l_cb = k
                .launch(
                    b,
                    K::IkW4Comb.idx(),
                    &[
                        (s_y, &[d as u32, k_route as u32, t as u32]),
                        (s_rw, &[k_route as u32, t as u32]),
                        (s_comb, &[d as u32, t as u32]),
                    ],
                    &[k_route as u32],
                    space_2d((d / 128) as u32, t as u32)?,
                )
                .map_err(|e| e.to_string())?;
            let n_cb = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_cb), after: vec![n_w2, n_rt] });

            let l_rl = k
                .launch(
                    b,
                    K::NcRelu2.idx(),
                    &[(s_comb, &[d as u32, t as u32]), (s_relu, &[d as u32, t as u32])],
                    &[16.0f32.to_bits()],
                    space_2d((d / 128) as u32, t as u32)?,
                )
                .map_err(|e| e.to_string())?;
            let n_rl = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_rl), after: vec![n_cb] });

            let l_wr = k
                .launch(
                    b,
                    K::NcWresWrite2.idx(),
                    &[
                        (s_st_in, &[d as u32, 3, t as u32]),
                        (s_comb, &[d as u32, t as u32]),
                        (s_relu, &[d as u32, t as u32]),
                        (s_wlg, &[3]),
                        (s_ret, &[3]),
                        (s_st_out, &[d as u32, 3, t as u32]),
                    ],
                    &[0.1f32.to_bits()],
                    space_2d((d / 128) as u32, t as u32)?,
                )
                .map_err(|e| e.to_string())?;
            let n_wr = nodes.len();
            nodes.push(Node { op: Operation::Tpc(l_wr), after: vec![n_rl] });

            let l_rn = k
                .launch(
                    b,
                    K::NcWresReadNorm.idx(),
                    &[
                        (s_st_out, &[d as u32, 3, t as u32]),
                        (s_rlg, &[3]),
                        (s_nw, &[d as u32]),
                        (s_rnorm, &[d as u32, t as u32]),
                    ],
                    &[1e-5f32.to_bits()],
                    space_1d(t as u32)?,
                )
                .map_err(|e| e.to_string())?;
            let _ = n_deq;
            nodes.push(Node { op: Operation::Tpc(l_rn), after: vec![n_wr] });

            if with_mme {
                // Launch 4 back-to-back MME GEMMs into disjoint outputs in parallel with the TPC chain!
                let mut prev = None;
                for &mc in &s_mc {
                    let g = direct_dense::bf16_nk(mm, mk, mn, [s_ma, s_mb, mc])
                        .map_err(|e| format!("stress gemm: {e:?}"))?;
                    let idx = nodes.len();
                    nodes.push(Node {
                        op: Operation::Gemm(g),
                        after: prev.into_iter().collect(),
                    });
                    prev = Some(idx);
                }
            }
            Ok(nodes)
        }
    };

    // Quiet baseline.
    run_one_dag(session, build_stress(false))?;
    let base_deq = download(session, buf, &bump, s_deq)?;
    let base_rids = download(session, buf, &bump, s_rids)?;
    let base_rw = download(session, buf, &bump, s_rw)?;
    let base_comb = download(session, buf, &bump, s_comb)?;
    let base_rnorm = download(session, buf, &bump, s_rnorm)?;

    // Concurrent MME-busy stress x 20 iterations.
    let dag_busy = session
        .prepare(|b| build_stress(true)(b).map_err(|e| -> Box<dyn std::error::Error> { e.into() }))
        .map_err(|e| format!("prepare stress DAG: {e}"))?;
    let seq: Vec<&PreparedDag> = vec![&dag_busy; 20];
    let run_res = session
        .run_sequence_streamed(&seq)
        .map_err(|e| format!("run stress DAG: {e}"));
    let rel_res = session
        .release(dag_busy)
        .map_err(|e| format!("release stress DAG: {e}"));
    run_res?;
    rel_res?;

    if download(session, buf, &bump, s_deq)? != base_deq {
        return Err("MME-busy stress altered mxfp4_deq output!".into());
    }
    if download(session, buf, &bump, s_rids)? != base_rids
        || download(session, buf, &bump, s_rw)? != base_rw
    {
        return Err("MME-busy stress altered nc_route output!".into());
    }
    if download(session, buf, &bump, s_comb)? != base_comb {
        return Err("MME-busy stress altered mxfp4_mv+comb output!".into());
    }
    if download(session, buf, &bump, s_rnorm)? != base_rnorm {
        return Err("MME-busy stress altered nc_wres+relu2 output!".into());
    }
    println!("[PASS] concurrent MME-busy stress (20x streamed parallel with 4x [256,3072]x[3072,3072] GEMMs): 0 differing bytes");
    Ok(())
}

/// Verifies bit-exact unpack and routed expert GEMV + MME equivalence on real Nano `layers.5`
/// experts `0..10` (`w1: [4096, 768]`, `w2: [768, 4096]`).
pub(super) fn check_real_nano_experts(
    session: &mut DagSession,
    k: &TableKernels<'_>,
    buf: ResidentBuffer,
    model_dir: &Path,
) -> Result<(), String> {
    let params_path = model_dir.join("params.json");
    if !params_path.is_file() {
        return Err(format!(
            "real Nano weights check requires params.json in {}",
            model_dir.display()
        ));
    }
    let spec = crate::engine::nemochonk::spec::NemoChonkSpec::from_dir(model_dir)
        .map_err(|e| format!("parse NemoChonkSpec: {e}"))?;
    let moe_block = spec
        .blocks
        .iter()
        .find_map(|b| match &b.ffn {
            Some(crate::engine::nemochonk::spec::FfnSpec::ShortcutMoe(m)) => Some(m),
            _ => None,
        })
        .ok_or("no ShortcutMoe block found in model spec")?;

    let d_lat = moe_block.experts.latent_dim as usize;
    let d_exp = moe_block.experts.expert_hidden_dim as usize;
    let k_route = spec.moe.num_experts_per_tok as usize;
    let clamp = spec.squared_relu_tanh_clamp_scale as f32;
    let sample_e = k_route; // 10 real experts from the first MoE block (layers.5 on Nano)

    let store =
        SafetensorsStore::open(model_dir).map_err(|e| format!("open safetensors: {e}"))?;
    let (wc1, ws1, ext1) =
        pack_mxfp4_safetensors_experts(&store, sample_e, d_exp, d_lat, |e| {
            (
                moe_block.experts.w1_weight_name(e as u64),
                moe_block.experts.w1_scale_name(e as u64),
            )
        })?;
    let (wc2, ws2, ext2) =
        pack_mxfp4_safetensors_experts(&store, sample_e, d_lat, d_exp, |e| {
            (
                moe_block.experts.w2_weight_name(e as u64),
                moe_block.experts.w2_scale_name(e as u64),
            )
        })?;

    let mut bump = Bump::new(buf);
    let s_wc1 = bump.alloc(ext1.code_bytes)?;
    let s_ws1 = bump.alloc(ext1.scale_bytes)?;
    let s_wc2 = bump.alloc(ext2.code_bytes)?;
    let s_ws2 = bump.alloc(ext2.scale_bytes)?;
    let s_u1 = bump.alloc((d_exp * d_lat * sample_e * 2) as u64)?;
    let s_u2 = bump.alloc((d_lat * d_exp * sample_e * 2) as u64)?;
    upload(session, buf, &bump, s_wc1, &wc1)?;
    upload(session, buf, &bump, s_ws1, &ws1)?;
    upload(session, buf, &bump, s_wc2, &wc2)?;
    upload(session, buf, &bump, s_ws2, &ws2)?;

    let (s_wc1_lo, e1_lo, s_wc1_hi, e1_hi) = split_mxfp4_codes(s_wc1, ext1)?;
    let (s_wc2_lo, e2_lo, s_wc2_hi, e2_hi) = split_mxfp4_codes(s_wc2, ext2)?;

    let nt1 = (d_exp / 256) as u32;
    let nt2 = (d_lat / 256) as u32;
    run_one_dag(session, |b| {
        let l1 = k
            .launch(
                b,
                K::Mxfp4Deq.idx(),
                &[
                    (s_wc1_lo, &[256, (d_lat / 2) as u32, nt1, e1_lo]),
                    (s_wc1_hi, &[256, (d_lat / 2) as u32, nt1, e1_hi]),
                    (s_ws1, &[256, (d_lat / 32) as u32, nt1, sample_e as u32]),
                    (s_u1, &[d_exp as u32, d_lat as u32, sample_e as u32, 1]),
                ],
                &[0, 1],
                space_3d_balanced(nt1, sample_e as u32, (d_lat / 32) as u32)?,
            )
            .map_err(|e| e.to_string())?;
        let l2 = k
            .launch(
                b,
                K::Mxfp4Deq.idx(),
                &[
                    (s_wc2_lo, &[256, (d_exp / 2) as u32, nt2, e2_lo]),
                    (s_wc2_hi, &[256, (d_exp / 2) as u32, nt2, e2_hi]),
                    (s_ws2, &[256, (d_exp / 32) as u32, nt2, sample_e as u32]),
                    (s_u2, &[d_lat as u32, d_exp as u32, sample_e as u32, 1]),
                ],
                &[0, 1],
                space_3d_balanced(nt2, sample_e as u32, (d_exp / 32) as u32)?,
            )
            .map_err(|e| e.to_string())?;
        Ok(vec![
            Node { op: Operation::Tpc(l1), after: vec![] },
            Node { op: Operation::Tpc(l2), after: vec![] },
        ])
    })?;

    let got_u1 = bytes_to_u16s(&download(session, buf, &bump, s_u1)?);
    let got_u2 = bytes_to_u16s(&download(session, buf, &bump, s_u2)?);
    for e in 0..sample_e {
        let want1 = unpack_tiled_mxfp4_to_kn_bf16(&wc1, &ws1, ext1, e)?;
        let slice1 = &got_u1[e * d_lat * d_exp..(e + 1) * d_lat * d_exp];
        if slice1 != want1.as_slice() {
            return Err(format!("real Nano expert {e} w1 mxfp4_deq bit mismatch!"));
        }
        let want2 = unpack_tiled_mxfp4_to_kn_bf16(&wc2, &ws2, ext2, e)?;
        let slice2 = &got_u2[e * d_exp * d_lat..(e + 1) * d_exp * d_lat];
        if slice2 != want2.as_slice() {
            return Err(format!("real Nano expert {e} w2 mxfp4_deq bit mismatch!"));
        }
    }

    // Now compare mxfp4_mv_w1 -> mxfp4_mv_w2 -> ik_w4_comb vs on-card MME Gemm(BLayout::Kn) on
    // real Nano expert 0..k_route for T=1!
    let mut rng = Rng::new(123456);
    let x_t1: Vec<u16> = (0..d_lat)
        .map(|_| f32_to_bf16_rne(rng.f32_sym(0.5)))
        .collect();
    let ids_t1: Vec<i32> = (0..k_route as i32).collect();
    let rw_t1: Vec<f32> = (0..k_route)
        .map(|i| 3.16 / (k_route as f32) * (0.8 + 0.04 * i as f32))
        .collect();
    let s_x = bump.alloc((d_lat * 2) as u64)?;
    let s_ids = bump.alloc((k_route * 4) as u64)?;
    let s_rw = bump.alloc((k_route * 4) as u64)?;
    let s_plan = bump.alloc(((1 + 5 * k_route) * 4) as u64)?;
    let s_act = bump.alloc((d_exp * k_route * 2) as u64)?;
    let s_y = bump.alloc((d_lat * k_route * 4) as u64)?;
    let s_out_mv = bump.alloc((d_lat * 2) as u64)?;
    // Reference MME Gemm on expert 0 unpacked matrix s_u1[0], s_u2[0]
    let s_mme_h = bump.alloc((d_exp * 2) as u64)?;
    let s_mme_a = bump.alloc((d_exp * 2) as u64)?;
    let s_mme_y = bump.alloc((d_lat * 2) as u64)?;
    upload(session, buf, &bump, s_x, &u16s_to_bytes(&x_t1))?;
    upload(session, buf, &bump, s_ids, &i32s_to_bytes(&ids_t1))?;
    upload(session, buf, &bump, s_rw, &f32s_to_bytes(&rw_t1))?;

    let w1_e0 = s_u1
        .subspan(0, (d_lat * d_exp * 2) as u64)
        .map_err(|e| e.to_string())?;
    let w2_e0 = s_u2
        .subspan(0, (d_exp * d_lat * 2) as u64)
        .map_err(|e| e.to_string())?;
    let g1 = Gemm::bf16(
        1,
        d_lat as u32,
        d_exp as u32,
        Bf16Matrix::new(s_x.address(), s_x.bytes(), d_lat as u32),
        Bf16Matrix::new(w1_e0.address(), w1_e0.bytes(), d_exp as u32),
        Bf16Matrix::new(s_mme_h.address(), s_mme_h.bytes(), d_exp as u32),
    )
    .map_err(|e| format!("mme g1: {e:?}"))?;
    let g2 = Gemm::bf16(
        1,
        d_exp as u32,
        d_lat as u32,
        Bf16Matrix::new(s_mme_a.address(), s_mme_a.bytes(), d_exp as u32),
        Bf16Matrix::new(w2_e0.address(), w2_e0.bytes(), d_lat as u32),
        Bf16Matrix::new(s_mme_y.address(), s_mme_y.bytes(), d_lat as u32),
    )
    .map_err(|e| format!("mme g2: {e:?}"))?;

    run_one_dag(session, |b| {
        let l_pl = k
            .launch(
                b,
                K::IkW4Plan.idx(),
                &[(s_ids, &[k_route as u32, 1]), (s_plan, &[(1 + 5 * k_route) as u32])],
                &[k_route as u32, 1, sample_e as u32],
                space_1d(1)?,
            )
            .map_err(|e| e.to_string())?;
        let l_w1 = k
            .launch(
                b,
                K::Mxfp4MvW1.idx(),
                &[
                    (s_x, &[d_lat as u32, 1]),
                    (s_plan, &[(1 + 5 * k_route) as u32]),
                    (s_wc1_lo, &[256, (d_lat / 2) as u32, nt1, e1_lo]),
                    (s_wc1_hi, &[256, (d_lat / 2) as u32, nt1, e1_hi]),
                    (s_ws1, &[256, (d_lat / 32) as u32, nt1, sample_e as u32]),
                    (s_act, &[d_exp as u32, k_route as u32, 1]),
                ],
                &[nt1, 2, k_route as u32, clamp.to_bits()],
                space_1d(nt1 * 2)?,
            )
            .map_err(|e| e.to_string())?;
        let l_w2 = k
            .launch(
                b,
                K::Mxfp4MvW2.idx(),
                &[
                    (s_act, &[d_exp as u32, k_route as u32, 1]),
                    (s_plan, &[(1 + 5 * k_route) as u32]),
                    (s_wc2_lo, &[256, (d_exp / 2) as u32, nt2, e2_lo]),
                    (s_wc2_hi, &[256, (d_exp / 2) as u32, nt2, e2_hi]),
                    (s_ws2, &[256, (d_exp / 32) as u32, nt2, sample_e as u32]),
                    (s_y, &[d_lat as u32, k_route as u32, 1]),
                ],
                &[nt2, 8, k_route as u32],
                space_1d(nt2 * 8)?,
            )
            .map_err(|e| e.to_string())?;
        let l_cb = k
            .launch(
                b,
                K::IkW4Comb.idx(),
                &[
                    (s_y, &[d_lat as u32, k_route as u32, 1]),
                    (s_rw, &[k_route as u32, 1]),
                    (s_out_mv, &[d_lat as u32, 1]),
                ],
                &[k_route as u32],
                space_2d((d_lat / 128) as u32, 1)?,
            )
            .map_err(|e| e.to_string())?;
        let l_act = k
            .launch(
                b,
                K::NcRelu2.idx(),
                &[(s_mme_h, &[d_exp as u32, 1]), (s_mme_a, &[d_exp as u32, 1])],
                &[clamp.to_bits()],
                space_2d((d_exp / 128) as u32, 1)?,
            )
            .map_err(|e| e.to_string())?;
        Ok(vec![
            Node { op: Operation::Tpc(l_pl), after: vec![] },
            Node { op: Operation::Tpc(l_w1), after: vec![0] },
            Node { op: Operation::Tpc(l_w2), after: vec![1] },
            Node { op: Operation::Tpc(l_cb), after: vec![2] },
            Node { op: Operation::Gemm(g1), after: vec![] },
            Node { op: Operation::Tpc(l_act), after: vec![4] },
            Node { op: Operation::Gemm(g2), after: vec![5] },
        ])
    })?;

    let got_y = bytes_to_f32s(&download(session, buf, &bump, s_y)?);
    let got_mme_y = bytes_to_u16s(&download(session, buf, &bump, s_mme_y)?);
    let got_out_mv = bytes_to_u16s(&download(session, buf, &bump, s_out_mv)?);

    // Compare expert 0 output from mxfp4_mv_w2 (deinterleaved per-128) vs MME Gemm(Kn) path!
    let mut max_abs = 0.0f32;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for blk in 0..(d_lat / 128) {
        for half in 0..64 {
            let even = got_y[blk * 128 + half];
            let odd = got_y[blk * 128 + 64 + half];
            for (c, mv_v) in [(blk * 128 + 2 * half, even), (blk * 128 + 2 * half + 1, odd)] {
                let mme_v = bf16_to_f32(got_mme_y[c]);
                max_abs = max_abs.max((mv_v - mme_v).abs());
                dot += f64::from(mv_v) * f64::from(mme_v);
                na += f64::from(mv_v) * f64::from(mv_v);
                nb += f64::from(mme_v) * f64::from(mme_v);
            }
        }
    }
    let cos = dot / (na * nb).sqrt();
    if !(cos > 0.9999 && got_out_mv.iter().all(|&b| bf16_to_f32(b).is_finite())) {
        return Err(format!(
            "real Nano expert 0 mv vs deq+MME mismatch: cos={cos:.7} max_abs={max_abs:.6}"
        ));
    }
    println!(
        "[PASS] real Nano {} experts 0..{sample_e} (62.9M weights): mxfp4_deq 0 bit errors; expert 0 mv vs deq+MME cos={cos:.7} max_abs={max_abs:.6}",
        moe_block.experts.prefix
    );
    Ok(())
}

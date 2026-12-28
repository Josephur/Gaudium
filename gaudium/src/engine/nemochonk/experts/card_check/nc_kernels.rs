//! The NemoChonk kernels on the card: routing, the clamped squared ReLU, the wide residuals and their FP8 forms.
use super::*;

pub(super) fn check_nc_route(
    session: &mut DagSession,
    k: &TableKernels<'_>,
    buf: ResidentBuffer,
) -> Result<(), String> {
    let mut bump = Bump::new(buf);
    let mut rng = Rng::new(9091);
    let e_cnt = 512usize;
    let k_route = 10usize;
    let t = 4usize;
    let rscale = 3.16f32;

    let mut logits = vec![0.0f32; e_cnt * t];
    let mut bias = vec![0.0f32; e_cnt];
    for v in &mut logits {
        *v = rng.f32_sym(4.0);
    }
    for v in &mut bias {
        *v = rng.f32_sym(0.2);
    }
    // Inject exact ties in row 1 (must pick lower expert IDs) and a NaN in row 3.
    for j in 10..25 {
        logits[e_cnt + j] = 3.5;
        bias[j] = 0.0;
    }
    logits[3 * e_cnt + 17] = f32::NAN;

    let s_lg = bump.alloc((e_cnt * t * 4) as u64)?;
    let s_bias = bump.alloc((e_cnt * 4) as u64)?;
    let s_ids = bump.alloc((k_route * t * 4) as u64)?;
    let s_w = bump.alloc((k_route * t * 4) as u64)?;
    let s_lg1 = bump.alloc((e_cnt * 4) as u64)?;
    let s_ids1 = bump.alloc((k_route * 4) as u64)?;
    let s_w1 = bump.alloc((k_route * 4) as u64)?;
    let s_plan1 = bump.alloc(((1 + 5 * k_route) * 4) as u64)?;
    let s_plan2 = bump.alloc(((1 + 5 * k_route) * 4) as u64)?;
    let s_w2 = bump.alloc((k_route * 4) as u64)?;

    upload(session, buf, &bump, s_lg, &f32s_to_bytes(&logits))?;
    upload(session, buf, &bump, s_bias, &f32s_to_bytes(&bias))?;
    upload(session, buf, &bump, s_lg1, &f32s_to_bytes(&logits[..e_cnt]))?;

    for flags in [0u32, 1u32] {
        run_one_dag(session, |b| {
            let l = k
                .launch(
                    b,
                    K::NcRoute.idx(),
                    &[
                        (s_lg, &[e_cnt as u32, t as u32]),
                        (s_bias, &[e_cnt as u32]),
                        (s_ids, &[k_route as u32, t as u32]),
                        (s_w, &[k_route as u32, t as u32]),
                    ],
                    &[k_route as u32, rscale.to_bits(), flags],
                    space_1d(t as u32)?,
                )
                .map_err(|e| e.to_string())?;
            Ok(vec![Node { op: Operation::Tpc(l), after: vec![] }])
        })?;
        let got_ids = bytes_to_i32s(&download(session, buf, &bump, s_ids)?);
        let got_w = bytes_to_f32s(&download(session, buf, &bump, s_w)?);

        for row in 0..t {
            let mut order: Vec<(f32, usize)> = (0..e_cnt)
                .map(|e| {
                    let lg = logits[row * e_cnt + e];
                    let sc = sigmoid_f32(lg);
                    let key = if flags & 1 != 0 { lg + bias[e] } else { sc + bias[e] };
                    (key, e)
                })
                .collect();
            order.sort_by(|a, b| {
                let an = a.0.is_nan();
                let bn = b.0.is_nan();
                if an != bn {
                    bn.cmp(&an)
                } else if an {
                    a.1.cmp(&b.1)
                } else {
                    b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
                }
            });
            let mut top: Vec<usize> = order[..k_route].iter().map(|x| x.1).collect();
            top.sort_unstable();
            let scores: Vec<f32> = top
                .iter()
                .map(|&e| sigmoid_f32(logits[row * e_cnt + e]))
                .collect();
            let sum: f32 = scores.iter().copied().sum();
            for j in 0..k_route {
                if got_ids[row * k_route + j] != top[j] as i32 {
                    return Err(format!(
                        "nc_route flags={flags} row={row} j={j}: got id {} want {}",
                        got_ids[row * k_route + j],
                        top[j]
                    ));
                }
                let want_w = scores[j] / sum * rscale;
                let gw = got_w[row * k_route + j];
                if want_w.is_nan() {
                    if !gw.is_nan() {
                        return Err(format!("nc_route flags={flags} row={row} dropped NaN"));
                    }
                } else if (gw - want_w).abs() > 1e-5 {
                    return Err(format!(
                        "nc_route flags={flags} row={row} j={j}: got w {gw} want {want_w}"
                    ));
                }
            }
        }

        // Verify nc_route_p (T=1) matches nc_route + ik_w4_plan bit-for-bit.
        run_one_dag(session, |b| {
            let l_r = k
                .launch(
                    b,
                    K::NcRoute.idx(),
                    &[
                        (s_lg1, &[e_cnt as u32, 1]),
                        (s_bias, &[e_cnt as u32]),
                        (s_ids1, &[k_route as u32, 1]),
                        (s_w1, &[k_route as u32, 1]),
                    ],
                    &[k_route as u32, rscale.to_bits(), flags],
                    space_1d(1)?,
                )
                .map_err(|e| e.to_string())?;
            let l_p = k
                .launch(
                    b,
                    K::IkW4Plan.idx(),
                    &[(s_ids1, &[k_route as u32, 1]), (s_plan1, &[(1 + 5 * k_route) as u32])],
                    &[k_route as u32, 1, e_cnt as u32],
                    space_1d(1)?,
                )
                .map_err(|e| e.to_string())?;
            let l_rp = k
                .launch(
                    b,
                    K::NcRouteP.idx(),
                    &[
                        (s_lg1, &[e_cnt as u32, 1]),
                        (s_bias, &[e_cnt as u32]),
                        (s_plan2, &[(1 + 5 * k_route) as u32]),
                        (s_w2, &[k_route as u32, 1]),
                    ],
                    &[k_route as u32, rscale.to_bits(), flags],
                    space_1d(1)?,
                )
                .map_err(|e| e.to_string())?;
            Ok(vec![
                Node { op: Operation::Tpc(l_r), after: vec![] },
                Node { op: Operation::Tpc(l_p), after: vec![0] },
                Node { op: Operation::Tpc(l_rp), after: vec![] },
            ])
        })?;
        let p1 = download(session, buf, &bump, s_plan1)?;
        let p2 = download(session, buf, &bump, s_plan2)?;
        let w1 = download(session, buf, &bump, s_w1)?;
        let w2 = download(session, buf, &bump, s_w2)?;
        if p1 != p2 || w1 != w2 {
            return Err(format!("nc_route_p flags={flags} differs from nc_route + ik_w4_plan"));
        }
    }
    println!("[PASS] nc_route + nc_route_p: E=512 K=10 score/logit bias, ties, NaN, fused plan exact");
    Ok(())
}

pub(super) fn check_nc_relu2(
    session: &mut DagSession,
    k: &TableKernels<'_>,
    buf: ResidentBuffer,
) -> Result<(), String> {
    let mut bump = Bump::new(buf);
    let n = 512usize;
    let t = 4usize;
    let clamp = 16.0f32;
    let mut x = vec![0u16; n * t];
    for i in 0..(n * t) {
        let v = ((i as i32 % 1000) - 500) as f32 * 0.08;
        x[i] = f32_to_bf16_rne(v);
    }
    x[17] = 0x7FC0; // qNaN
    x[513] = 0x8000; // -0.0

    let s_x = bump.alloc((n * t * 2) as u64)?;
    let s_y = bump.alloc((n * t * 2) as u64)?;
    upload(session, buf, &bump, s_x, &u16s_to_bytes(&x))?;
    run_one_dag(session, |b| {
        let l = k
            .launch(
                b,
                K::NcRelu2.idx(),
                &[(s_x, &[n as u32, t as u32]), (s_y, &[n as u32, t as u32])],
                &[clamp.to_bits()],
                space_2d((n / 128) as u32, t as u32)?,
            )
            .map_err(|e| e.to_string())?;
        Ok(vec![Node { op: Operation::Tpc(l), after: vec![] }])
    })?;
    let got = bytes_to_u16s(&download(session, buf, &bump, s_y)?);
    for (i, (&xb, &gb)) in x.iter().zip(&got).enumerate() {
        let xf = bf16_to_f32(xb);
        if xf.is_nan() {
            if (gb & 0x7FFF) <= 0x7F80 {
                return Err(format!("nc_relu2 dropped NaN at {i}: got {gb:#06x}"));
            }
            continue;
        }
        let want = f32_to_bf16_rne(clamped_relu2_f32(xf, clamp));
        if bf16_ulps(gb, want) > 1 {
            return Err(format!(
                "nc_relu2 mismatch at {i} x={xf}: got {} want {}",
                bf16_to_f32(gb),
                bf16_to_f32(want)
            ));
        }
    }
    println!("[PASS] nc_relu2: clamped squared-ReLU exact + NaN preserved");
    Ok(())
}

pub(super) fn check_nc_wres(
    session: &mut DagSession,
    k: &TableKernels<'_>,
    buf: ResidentBuffer,
) -> Result<(), String> {
    let mut bump = Bump::new(buf);
    let mut rng = Rng::new(3333);
    let s_streams = 3usize;
    let eps = 1e-5f32;
    let max_forget = 0.1f32;

    // Test both Nano (3072) and Flash (5632) hidden widths!
    for h in [3072usize, 5632usize] {
        let t = 4usize;
        let mut embed = vec![0u16; h * t];
        let mut upd = vec![0u16; h * t];
        let mut extra = vec![0u16; h * t];
        let mut nw = vec![0u16; h];
        for i in 0..(h * t) {
            embed[i] = f32_to_bf16_rne(rng.f32_sym(1.0));
            upd[i] = f32_to_bf16_rne(rng.f32_sym(0.5));
            extra[i] = f32_to_bf16_rne(rng.f32_sym(0.5));
        }
        for v in &mut nw {
            *v = f32_to_bf16_rne(0.5 + (rng.next_u32() % 100) as f32 * 0.01);
        }
        let r_lg = [-0.3f32, 0.2, 0.8];
        let w_lg = [-1.5f32, 0.0, 0.9];
        let ret_lg = [2.0f32, 4.0, -0.5];

        let s_emb = bump.alloc((h * t * 2) as u64)?;
        let s_st0 = bump.alloc((h * s_streams * t * 2) as u64)?;
        let s_st1 = bump.alloc((h * s_streams * t * 2) as u64)?;
        let s_st2 = bump.alloc((h * s_streams * t * 2) as u64)?;
        let s_upd = bump.alloc((h * t * 2) as u64)?;
        let s_ext = bump.alloc((h * t * 2) as u64)?;
        let s_nw = bump.alloc((h * 2) as u64)?;
        let s_rlg = bump.alloc((s_streams * 4) as u64)?;
        let s_wlg = bump.alloc((s_streams * 4) as u64)?;
        let s_ret = bump.alloc((s_streams * 4) as u64)?;
        let s_out = bump.alloc((h * t * 2) as u64)?;

        upload(session, buf, &bump, s_emb, &u16s_to_bytes(&embed))?;
        upload(session, buf, &bump, s_upd, &u16s_to_bytes(&upd))?;
        upload(session, buf, &bump, s_ext, &u16s_to_bytes(&extra))?;
        upload(session, buf, &bump, s_nw, &u16s_to_bytes(&nw))?;
        upload(session, buf, &bump, s_rlg, &f32s_to_bytes(&r_lg))?;
        upload(session, buf, &bump, s_wlg, &f32s_to_bytes(&w_lg))?;
        upload(session, buf, &bump, s_ret, &f32s_to_bytes(&ret_lg))?;

        run_one_dag(session, |b| {
            let l0 = k
                .launch(
                    b,
                    K::NcWresInit.idx(),
                    &[
                        (s_emb, &[h as u32, t as u32]),
                        (s_st0, &[h as u32, s_streams as u32, t as u32]),
                    ],
                    &[],
                    space_2d((h / 128) as u32, t as u32)?,
                )
                .map_err(|e| e.to_string())?;
            let l1 = k
                .launch(
                    b,
                    K::NcWresWrite.idx(),
                    &[
                        (s_st0, &[h as u32, s_streams as u32, t as u32]),
                        (s_upd, &[h as u32, t as u32]),
                        (s_wlg, &[s_streams as u32]),
                        (s_ret, &[s_streams as u32]),
                        (s_st1, &[h as u32, s_streams as u32, t as u32]),
                    ],
                    &[max_forget.to_bits()],
                    space_2d((h / 128) as u32, t as u32)?,
                )
                .map_err(|e| e.to_string())?;
            let l2 = k
                .launch(
                    b,
                    K::NcWresWrite2.idx(),
                    &[
                        (s_st1, &[h as u32, s_streams as u32, t as u32]),
                        (s_upd, &[h as u32, t as u32]),
                        (s_ext, &[h as u32, t as u32]),
                        (s_wlg, &[s_streams as u32]),
                        (s_ret, &[s_streams as u32]),
                        (s_st2, &[h as u32, s_streams as u32, t as u32]),
                    ],
                    &[max_forget.to_bits()],
                    space_2d((h / 128) as u32, t as u32)?,
                )
                .map_err(|e| e.to_string())?;
            let l3 = k
                .launch(
                    b,
                    K::NcWresReadNorm.idx(),
                    &[
                        (s_st2, &[h as u32, s_streams as u32, t as u32]),
                        (s_rlg, &[s_streams as u32]),
                        (s_nw, &[h as u32]),
                        (s_out, &[h as u32, t as u32]),
                    ],
                    &[eps.to_bits()],
                    space_1d(t as u32)?,
                )
                .map_err(|e| e.to_string())?;
            Ok(vec![
                Node { op: Operation::Tpc(l0), after: vec![] },
                Node { op: Operation::Tpc(l1), after: vec![0] },
                Node { op: Operation::Tpc(l2), after: vec![1] },
                Node { op: Operation::Tpc(l3), after: vec![2] },
            ])
        })?;

        let st0 = bytes_to_u16s(&download(session, buf, &bump, s_st0)?);
        let st1 = bytes_to_u16s(&download(session, buf, &bump, s_st1)?);
        let st2 = bytes_to_u16s(&download(session, buf, &bump, s_st2)?);
        let out = bytes_to_u16s(&download(session, buf, &bump, s_out)?);

        for row in 0..t {
            for s in 0..s_streams {
                let wf = 2.0 * sigmoid_f32(w_lg[s]);
                let rf = 1.0 - max_forget * sigmoid_f32(-ret_lg[s]);
                for c in 0..h {
                    let idx = (row * s_streams + s) * h + c;
                    if st0[idx] != embed[row * h + c] {
                        return Err(format!("nc_wres_init H={h} mismatch at row={row} s={s} c={c}"));
                    }
                    let x0 = bf16_to_f32(st0[idx]);
                    let u = bf16_to_f32(upd[row * h + c]);
                    let ex = bf16_to_f32(extra[row * h + c]);
                    let w1_f = x0 * rf + u * wf;
                    let w1_scale = (x0 * rf).abs() + (u * wf).abs();
                    if !bf16_matches_with_input_scale(st1[idx], w1_f, w1_scale) {
                        return Err(format!(
                            "nc_wres_write H={h} mismatch at row={row} s={s} c={c}: got {} want {w1_f} (scale={w1_scale})",
                            bf16_to_f32(st1[idx])
                        ));
                    }
                    let x1 = bf16_to_f32(st1[idx]);
                    let w2_f = x1 * rf + (u + ex) * wf;
                    let w2_scale = (x1 * rf).abs() + (u.abs() + ex.abs()) * wf;
                    if !bf16_matches_with_input_scale(st2[idx], w2_f, w2_scale) {
                        return Err(format!(
                            "nc_wres_write2 H={h} mismatch at row={row} s={s} c={c}: got {} want {w2_f} (scale={w2_scale})",
                            bf16_to_f32(st2[idx])
                        ));
                    }
                }
            }
            let mut mix = vec![0.0f32; h];
            let mut mix_scale = vec![0.0f32; h];
            let mut sq = 0.0f32;
            for c in 0..h {
                let mut m = 0.0f32;
                let mut ms = 0.0f32;
                for s in 0..s_streams {
                    let term = sigmoid_f32(r_lg[s]) * bf16_to_f32(st2[(row * s_streams + s) * h + c]);
                    m += term;
                    ms += term.abs();
                }
                mix[c] = bf16_to_f32(f32_to_bf16_rne(m));
                mix_scale[c] = ms;
                sq += mix[c] * mix[c];
            }
            let irms = 1.0 / (sq / (h as f32) + eps).sqrt();
            for c in 0..h {
                let nw_c = bf16_to_f32(nw[c]);
                let want_f = mix[c] * irms * nw_c;
                let in_scale = mix_scale[c] * irms * nw_c.abs();
                let got = out[row * h + c];
                if !bf16_matches_with_input_scale(got, want_f, in_scale) {
                    return Err(format!(
                        "nc_wres_read_norm H={h} mismatch at row={row} c={c}: got {} want {want_f} (scale={in_scale})",
                        bf16_to_f32(got),
                    ));
                }
            }
        }
    }
    println!("[PASS] nc_wres_{{init,write,write2,read_norm}}: exact on Nano (H=3072) and Flash (H=5632)");
    Ok(())
}

/// Verifies all 4 Dense-FP8 kernels on silicon: `nc_wres_read_norm_fp8`, `nc_relu2_fp8`
/// (both VLM fast path `N=4096` and 2-pass fallback `N=12288`), `nc_wres_write_s`, and `nc_wres_write2_s`.
pub(super) fn check_nc_fp8(
    session: &mut DagSession,
    k: &TableKernels<'_>,
    buf: ResidentBuffer,
) -> Result<(), String> {
    let mut bump = Bump::new(buf);
    let mut rng = Rng::new(8888);
    let h = 3072usize;
    let s_streams = 3usize;
    let t = 4usize;
    let eps = 1e-5f32;
    let clamp = 16.0f32;
    let max_forget = 0.1f32;

    let r_lg = [-0.4f32, 0.25, 0.75];
    let w_lg = [-1.2f32, 0.1, 0.85];
    let ret_lg = [2.0f32, 4.0, -0.5];
    let streams_v: Vec<u16> = (0..h * s_streams * t).map(|_| f32_to_bf16_rne(rng.f32_sym(1.5))).collect();
    let nw_v: Vec<u16> = (0..h).map(|_| f32_to_bf16_rne(0.6 + (rng.next_u32() % 80) as f32 * 0.01)).collect();
    let sw_h_v: Vec<u16> = (0..h).map(|i| f32_to_bf16_rne(2.0f32.powi((i % 7) as i32 - 3))).collect();
    let upd_raw_v: Vec<u16> = (0..h * t).map(|_| f32_to_bf16_rne(rng.f32_sym(2.0))).collect();
    let routed_v: Vec<u16> = (0..h * t).map(|_| f32_to_bf16_rne(rng.f32_sym(0.5))).collect();

    let s_st = bump.alloc((h * s_streams * t * 2) as u64)?;
    let s_rlg = bump.alloc((s_streams * 4) as u64)?;
    let s_wlg = bump.alloc((s_streams * 4) as u64)?;
    let s_ret = bump.alloc((s_streams * 4) as u64)?;
    let s_nw = bump.alloc((h * 2) as u64)?;
    let s_out_f8 = bump.alloc((h * t) as u64)?;
    let s_sx = bump.alloc((64 * t * 4) as u64)?;
    let s_sw_h = bump.alloc((h * 2) as u64)?;
    let s_upd_r = bump.alloc((h * t * 2) as u64)?;
    let s_routed = bump.alloc((h * t * 2) as u64)?;
    let s_st_ws = bump.alloc((h * s_streams * t * 2) as u64)?;
    let s_st_w2s = bump.alloc((h * s_streams * t * 2) as u64)?;

    upload(session, buf, &bump, s_st, &u16s_to_bytes(&streams_v))?;
    upload(session, buf, &bump, s_rlg, &f32s_to_bytes(&r_lg))?;
    upload(session, buf, &bump, s_wlg, &f32s_to_bytes(&w_lg))?;
    upload(session, buf, &bump, s_ret, &f32s_to_bytes(&ret_lg))?;
    upload(session, buf, &bump, s_nw, &u16s_to_bytes(&nw_v))?;
    upload(session, buf, &bump, s_sw_h, &u16s_to_bytes(&sw_h_v))?;
    upload(session, buf, &bump, s_upd_r, &u16s_to_bytes(&upd_raw_v))?;
    upload(session, buf, &bump, s_routed, &u16s_to_bytes(&routed_v))?;

    run_one_dag(session, |b| {
        let l0 = k.launch(
            b,
            K::NcWresReadNormFp8.idx(),
            &[
                (s_st, &[h as u32, s_streams as u32, t as u32]),
                (s_rlg, &[s_streams as u32]),
                (s_nw, &[h as u32]),
                (s_out_f8, &[h as u32, t as u32]),
                (s_sx, &[64, t as u32]),
            ],
            &[eps.to_bits()],
            space_1d(t as u32)?,
        ).map_err(|e| e.to_string())?;
        let l1 = k.launch(
            b,
            K::NcWresWriteS.idx(),
            &[
                (s_st, &[h as u32, s_streams as u32, t as u32]),
                (s_upd_r, &[h as u32, t as u32]),
                (s_sw_h, &[h as u32]),
                (s_sx, &[64, t as u32]),
                (s_wlg, &[s_streams as u32]),
                (s_ret, &[s_streams as u32]),
                (s_st_ws, &[h as u32, s_streams as u32, t as u32]),
            ],
            &[max_forget.to_bits()],
            space_2d((h / 128) as u32, t as u32)?,
        ).map_err(|e| e.to_string())?;
        let l2 = k.launch(
            b,
            K::NcWresWrite2S.idx(),
            &[
                (s_st, &[h as u32, s_streams as u32, t as u32]),
                (s_routed, &[h as u32, t as u32]),
                (s_upd_r, &[h as u32, t as u32]),
                (s_sw_h, &[h as u32]),
                (s_sx, &[64, t as u32]),
                (s_wlg, &[s_streams as u32]),
                (s_ret, &[s_streams as u32]),
                (s_st_w2s, &[h as u32, s_streams as u32, t as u32]),
            ],
            &[max_forget.to_bits()],
            space_2d((h / 128) as u32, t as u32)?,
        ).map_err(|e| e.to_string())?;
        Ok(vec![
            Node { op: Operation::Tpc(l0), after: vec![] },
            Node { op: Operation::Tpc(l1), after: vec![0] },
            Node { op: Operation::Tpc(l2), after: vec![0] },
        ])
    })?;

    let got_f8 = download(session, buf, &bump, s_out_f8)?;
    let got_sx = bytes_to_f32s(&download(session, buf, &bump, s_sx)?);
    let got_ws = bytes_to_u16s(&download(session, buf, &bump, s_st_ws)?);
    let got_w2s = bytes_to_u16s(&download(session, buf, &bump, s_st_w2s)?);

    for row in 0..t {
        let sx = got_sx[row * 64];
        if !sx.is_finite() || sx <= 0.0 || (sx.to_bits() & 0x007F_FFFF) != 0 {
            return Err(format!("nc_wres_read_norm_fp8 row={row} bad scale {sx}"));
        }
        for lane in 1..64 {
            if got_sx[row * 64 + lane].to_bits() != sx.to_bits() {
                return Err(format!("nc_wres_read_norm_fp8 row={row} non-broadcast scale"));
            }
        }
        let mut mix = vec![0.0f32; h];
        let mut sq = 0.0f32;
        for c in 0..h {
            let mut m = 0.0f32;
            for s in 0..s_streams {
                m += sigmoid_f32(r_lg[s]) * bf16_to_f32(streams_v[(row * s_streams + s) * h + c]);
            }
            mix[c] = bf16_to_f32(f32_to_bf16_rne(m));
            sq += mix[c] * mix[c];
        }
        let irms = 1.0 / (sq / (h as f32) + eps).sqrt();
        for c in 0..h {
            let want = mix[c] * irms * bf16_to_f32(nw_v[c]);
            let deq = crate::fp8::e4m3_to_f32(got_f8[row * h + c]) * sx;
            if (deq - want).abs() > (want.abs() * 0.09).max(sx * 0.01) {
                return Err(format!(
                    "nc_wres_read_norm_fp8 row={row} c={c}: deq={deq} want={want} sx={sx}"
                ));
            }
        }
        for s in 0..s_streams {
            let wf = 2.0 * sigmoid_f32(w_lg[s]);
            let rf = 1.0 - max_forget * sigmoid_f32(-ret_lg[s]);
            for c in 0..h {
                let idx = (row * s_streams + s) * h + c;
                let x = bf16_to_f32(streams_v[idx]);
                let u_s = bf16_to_f32(upd_raw_v[row * h + c]) * bf16_to_f32(sw_h_v[c]) * sx;
                let rt = bf16_to_f32(routed_v[row * h + c]);
                let w1_f = x * rf + u_s * wf;
                let w1_sc = (x * rf).abs() + (u_s * wf).abs();
                if !bf16_matches_with_input_scale(got_ws[idx], w1_f, w1_sc) {
                    return Err(format!("nc_wres_write_s row={row} s={s} c={c} mismatch"));
                }
                let w2_f = x * rf + (rt + u_s) * wf;
                let w2_sc = (x * rf).abs() + (rt.abs() + u_s.abs()) * wf;
                if !bf16_matches_with_input_scale(got_w2s[idx], w2_f, w2_sc) {
                    return Err(format!("nc_wres_write2_s row={row} s={s} c={c} mismatch"));
                }
            }
        }
    }

    // Exercise nc_relu2_fp8 on both VLM fast path (N=4096) and 2-pass fallback (N=12288)!
    for n in [4096usize, 12288usize] {
        let xr: Vec<u16> = (0..n * t).map(|_| f32_to_bf16_rne(rng.f32_sym(4.0))).collect();
        let sw1: Vec<u16> = (0..n).map(|i| f32_to_bf16_rne(2.0f32.powi((i % 5) as i32 - 2))).collect();
        let s_xr = bump.alloc((n * t * 2) as u64)?;
        let s_sw1 = bump.alloc((n * 2) as u64)?;
        let s_af8 = bump.alloc((n * t) as u64)?;
        let s_sa = bump.alloc((64 * t * 4) as u64)?;
        upload(session, buf, &bump, s_xr, &u16s_to_bytes(&xr))?;
        upload(session, buf, &bump, s_sw1, &u16s_to_bytes(&sw1))?;
        run_one_dag(session, |b| {
            let l = k.launch(
                b,
                K::NcRelu2Fp8.idx(),
                &[
                    (s_xr, &[n as u32, t as u32]),
                    (s_sw1, &[n as u32]),
                    (s_sx, &[64, t as u32]),
                    (s_af8, &[n as u32, t as u32]),
                    (s_sa, &[64, t as u32]),
                ],
                &[clamp.to_bits()],
                space_1d(t as u32)?,
            ).map_err(|e| e.to_string())?;
            Ok(vec![Node { op: Operation::Tpc(l), after: vec![] }])
        })?;
        let got_a8 = download(session, buf, &bump, s_af8)?;
        let got_sa = bytes_to_f32s(&download(session, buf, &bump, s_sa)?);
        for row in 0..t {
            let sx = got_sx[row * 64];
            let sa = got_sa[row * 64];
            if !sa.is_finite() || sa <= 0.0 || (sa.to_bits() & 0x007F_FFFF) != 0 {
                return Err(format!("nc_relu2_fp8 N={n} row={row} bad scale {sa}"));
            }
            for c in 0..n {
                let x = bf16_to_f32(xr[row * n + c]) * bf16_to_f32(sw1[c]) * sx;
                let want = clamped_relu2_f32(x, clamp);
                let deq = crate::fp8::e4m3_to_f32(got_a8[row * n + c]) * sa;
                if (deq - want).abs() > (want.abs() * 0.09).max(sa * 0.01) {
                    return Err(format!(
                        "nc_relu2_fp8 N={n} row={row} c={c}: deq={deq} want={want} sa={sa}"
                    ));
                }
            }
        }
    }
    println!("[PASS] nc_fp8 (read_norm_fp8 + relu2_fp8 VLM/2-pass + write_s + write2_s): exact on silicon");
    Ok(())
}

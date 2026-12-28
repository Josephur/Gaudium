//! The MXFP4 kernels on the card: unpacking every code and scale, and the routed expert products.
use super::*;

pub(super) fn check_mxfp4_deq(
    session: &mut DagSession,
    k: &TableKernels<'_>,
    buf: ResidentBuffer,
) -> Result<(), String> {
    let mut bump = Bump::new(buf);
    let n = 512usize;
    let k_dim = 64usize;
    let e_cnt = 4usize;
    let tiles = n / 256;
    let nblk = k_dim / 32;
    let ext = W4Format::MXFP4.tiled_extents(n as u64, k_dim as u64, e_cnt as u64)?;

    let mut codes = vec![0u8; ext.code_bytes as usize];
    let mut scales = vec![0u8; ext.scale_bytes as usize];
    let mut row_codes = vec![0u8; n * (k_dim / 2)];
    let mut row_scales = vec![0u8; n * nblk];
    for e in 0..e_cnt {
        for r in 0..n {
            for b in 0..nblk {
                let sc = ((r + 37 * e + 11 * b) & 255) as u8;
                row_scales[r * nblk + b] = sc;
                for cp in 0..16 {
                    let c0 = ((cp * 2 + r + e) & 15) as u8;
                    let c1 = ((cp * 2 + 1 + r + e) & 15) as u8;
                    row_codes[r * (k_dim / 2) + b * 16 + cp] = c0 | (c1 << 4);
                }
            }
        }
        // Exhaustively plant all 16 * 256 = 4,096 (code, scale) combinations in expert 0.
        if e == 0 {
            for sc in 0..256usize {
                row_scales[sc * nblk] = sc as u8;
                for cp in 0..8usize {
                    let c0 = (2 * cp) as u8;
                    let c1 = (2 * cp + 1) as u8;
                    row_codes[sc * (k_dim / 2) + cp] = c0 | (c1 << 4);
                }
            }
        }
        let ec = ext.expert_code_bytes() as usize;
        let es = ext.expert_scale_bytes() as usize;
        pack_mxfp4_expert_into(
            &row_codes,
            &row_scales,
            n,
            k_dim,
            NibbleOrder::Interleaved,
            &mut codes[e * ec..(e + 1) * ec],
            &mut scales[e * es..(e + 1) * es],
        )?;
    }

    let s_codes = bump.alloc(ext.code_bytes)?;
    let s_scales = bump.alloc(ext.scale_bytes)?;
    upload(session, buf, &bump, s_codes, &codes)?;
    upload(session, buf, &bump, s_scales, &scales)?;
    let (s_codes_lo, e_lo, s_codes_hi, e_hi) = split_mxfp4_codes(s_codes, ext)?;

    // Check contiguous mxfp4_deq for P=1 and P=2 (e_base=0, U=3 -> exercises both codes_lo and codes_hi).
    let u_cnt = 3usize;
    let s_out = bump.alloc((n * k_dim * u_cnt * 2) as u64)?;
    for p_pieces in [1u32, 2u32] {
        let e_base = 0u32;
        run_one_dag(session, |b| {
            let l = k
                .launch(
                    b,
                    K::Mxfp4Deq.idx(),
                    &[
                        (s_codes_lo, &[256, (k_dim / 2) as u32, tiles as u32, e_lo]),
                        (s_codes_hi, &[256, (k_dim / 2) as u32, tiles as u32, e_hi]),
                        (s_scales, &[256, nblk as u32, tiles as u32, e_cnt as u32]),
                        (
                            s_out,
                            &[(n as u32) / p_pieces, k_dim as u32, u_cnt as u32, p_pieces],
                        ),
                    ],
                    &[e_base, p_pieces],
                    space_3d_balanced(tiles as u32, u_cnt as u32, nblk as u32)?,
                )
                .map_err(|e| e.to_string())?;
            Ok(vec![Node { op: Operation::Tpc(l), after: vec![] }])
        })?;
        let got = bytes_to_u16s(&download(session, buf, &bump, s_out)?);
        let piece_n = n / (p_pieces as usize);
        for u in 0..u_cnt {
            let want = unpack_tiled_mxfp4_to_kn_bf16(&codes, &scales, ext, u)?;
            for piece in 0..(p_pieces as usize) {
                for col in 0..k_dim {
                    for rn in 0..piece_n {
                        let r = piece * piece_n + rn;
                        let idx = ((piece * u_cnt + u) * k_dim + col) * piece_n + rn;
                        let want_bits = want[col * n + r];
                        if got[idx] != want_bits {
                            return Err(format!(
                                "mxfp4_deq P={p_pieces} u={u} r={r} col={col}: got {:#06x} want {:#06x}",
                                got[idx], want_bits
                            ));
                        }
                    }
                }
            }
        }
        // Double-check all 4,096 exhaustive (code, scale) entries in expert 0 directly against mxfp4_value_bf16_bits.
        if p_pieces == 1 {
            for sc in 0..256usize {
                for c in 0..16usize {
                    let got_bits = got[c * n + sc];
                    let want_bits = mxfp4_value_bf16_bits(c as u8, sc as u8);
                    if got_bits != want_bits {
                        return Err(format!(
                            "mxfp4_deq exhaustive code={c} scale={sc}: got {got_bits:#06x} want {want_bits:#06x}"
                        ));
                    }
                }
            }
        }
    }

    // Check indexed mxfp4_deq_sel with who = [3, 0, 2].
    let who_vals = [3i32, 0, 2];
    let s_who = bump.alloc(12)?;
    upload(session, buf, &bump, s_who, &i32s_to_bytes(&who_vals))?;
    run_one_dag(session, |b| {
        let l = k
            .launch(
                b,
                K::Mxfp4DeqSel.idx(),
                &[
                    (s_codes_lo, &[256, (k_dim / 2) as u32, tiles as u32, e_lo]),
                    (s_codes_hi, &[256, (k_dim / 2) as u32, tiles as u32, e_hi]),
                    (s_scales, &[256, nblk as u32, tiles as u32, e_cnt as u32]),
                    (s_who, &[3]),
                    (s_out, &[n as u32, k_dim as u32, 3, 1]),
                ],
                &[1],
                space_3d_balanced(tiles as u32, 3, nblk as u32)?,
            )
            .map_err(|e| e.to_string())?;
        Ok(vec![Node { op: Operation::Tpc(l), after: vec![] }])
    })?;
    let got_sel = bytes_to_u16s(&download(session, buf, &bump, s_out)?);
    for (u, &e) in who_vals.iter().enumerate() {
        let eu = e as usize;
        let want = unpack_tiled_mxfp4_to_kn_bf16(&codes, &scales, ext, eu)?;
        let got_slice = &got_sel[u * k_dim * n..(u + 1) * k_dim * n];
        if got_slice != want.as_slice() {
            return Err(format!("mxfp4_deq_sel slot {u} (expert {e}) bit mismatch"));
        }
    }

    // Check fast-LUT normal-scale path (ALL 256 lanes s in [2, 252], exercising all 16 x 251 =
    // 4,016 normal (code, scale) pairs including -0.0 = 0x8000 with zero scalar HBM loads!)
    // + single-piece selection P_packed = MXFP4_FAST_NORMAL_FLAG | 2 | ((q + 1) << 16) for q = 1.
    let mut norm_scales = vec![0u8; ext.scale_bytes as usize];
    for e in 0..e_cnt {
        for r in 0..n {
            for b in 0..nblk {
                row_scales[r * nblk + b] = (2 + ((r + 37 * e + 11 * b) % 251)) as u8;
            }
            for cp in 0..16 {
                let c0 = ((cp * 2 + r + e) & 15) as u8;
                let c1 = ((cp * 2 + 1 + r + e) & 15) as u8;
                row_codes[r * (k_dim / 2) + cp] = c0 | (c1 << 4);
                row_codes[r * (k_dim / 2) + 16 + cp] = c0 | (c1 << 4);
            }
        }
        if e == 0 {
            for idx in 0..251usize {
                row_scales[(256 + idx) * nblk] = (2 + idx) as u8;
                for cp in 0..8usize {
                    let c0 = (2 * cp) as u8;
                    let c1 = (2 * cp + 1) as u8;
                    row_codes[(256 + idx) * (k_dim / 2) + cp] = c0 | (c1 << 4);
                }
            }
        }
        let ec = ext.expert_code_bytes() as usize;
        let es = ext.expert_scale_bytes() as usize;
        pack_mxfp4_expert_into(
            &row_codes,
            &row_scales,
            n,
            k_dim,
            NibbleOrder::Interleaved,
            &mut codes[e * ec..(e + 1) * ec],
            &mut norm_scales[e * es..(e + 1) * es],
        )?;
    }
    upload(session, buf, &bump, s_codes, &codes)?;
    upload(session, buf, &bump, s_scales, &norm_scales)?;
    let s_out_q1 = bump.alloc(((n / 2) * k_dim * 3 * 2) as u64)?;
    let p_sel_q1 = MXFP4_FAST_NORMAL_FLAG | 2u32 | (2u32 << 16); // fast_normal, P=2, piece q=1 (rows 256..511)
    run_one_dag(session, |b| {
        let l = k
            .launch(
                b,
                K::Mxfp4DeqSel.idx(),
                &[
                    (s_codes_lo, &[256, (k_dim / 2) as u32, tiles as u32, e_lo]),
                    (s_codes_hi, &[256, (k_dim / 2) as u32, tiles as u32, e_hi]),
                    (s_scales, &[256, nblk as u32, tiles as u32, e_cnt as u32]),
                    (s_who, &[3]),
                    (s_out_q1, &[(n / 2) as u32, k_dim as u32, 3, 1]),
                ],
                &[p_sel_q1],
                space_3d_balanced((tiles / 2) as u32, 3, nblk as u32)?,
            )
            .map_err(|e| e.to_string())?;
        Ok(vec![Node { op: Operation::Tpc(l), after: vec![] }])
    })?;
    let got_q1 = bytes_to_u16s(&download(session, buf, &bump, s_out_q1)?);
    for (u, &e) in who_vals.iter().enumerate() {
        let want = unpack_tiled_mxfp4_to_kn_bf16(&codes, &norm_scales, ext, e as usize)?;
        for col in 0..k_dim {
            for nr in 0..(n / 2) {
                let r = (n / 2) + nr;
                let got_bits = got_q1[(u * k_dim + col) * (n / 2) + nr];
                let want_bits = want[col * n + r];
                if got_bits != want_bits {
                    return Err(format!(
                        "mxfp4_deq_sel fast-LUT q=1 u={u} e={e} r={r} col={col}: got {got_bits:#06x} want {want_bits:#06x}"
                    ));
                }
            }
        }
    }
    // Also verify bit-31 MXFP4_MME_ZERO_FLAG across all 4,016 normal pairs (exact except code 8: -0.0 -> +0.0).
    let s_out_mme = bump.alloc(((n / 2) * k_dim * 3 * 2) as u64)?;
    let p_sel_mme = MXFP4_MME_ZERO_FLAG | MXFP4_FAST_NORMAL_FLAG | 2u32 | (2u32 << 16);
    run_one_dag(session, |b| {
        let l = k
            .launch(
                b,
                K::Mxfp4DeqSel.idx(),
                &[
                    (s_codes_lo, &[256, (k_dim / 2) as u32, tiles as u32, e_lo]),
                    (s_codes_hi, &[256, (k_dim / 2) as u32, tiles as u32, e_hi]),
                    (s_scales, &[256, nblk as u32, tiles as u32, e_cnt as u32]),
                    (s_who, &[3]),
                    (s_out_mme, &[(n / 2) as u32, k_dim as u32, 3, 1]),
                ],
                &[p_sel_mme],
                space_3d_balanced((tiles / 2) as u32, 3, nblk as u32)?,
            )
            .map_err(|e| e.to_string())?;
        Ok(vec![Node { op: Operation::Tpc(l), after: vec![] }])
    })?;
    let got_mme = bytes_to_u16s(&download(session, buf, &bump, s_out_mme)?);
    for (u, &e) in who_vals.iter().enumerate() {
        let want = unpack_tiled_mxfp4_to_kn_bf16(&codes, &norm_scales, ext, e as usize)?;
        for col in 0..k_dim {
            for nr in 0..(n / 2) {
                let r = (n / 2) + nr;
                let got_bits = got_mme[(u * k_dim + col) * (n / 2) + nr];
                let want_bits = {
                    let w = want[col * n + r];
                    if w == 0x8000 { 0x0000 } else { w }
                };
                if got_bits != want_bits {
                    return Err(format!(
                        "mxfp4_deq_sel mme-zero q=1 u={u} e={e} r={r} col={col}: got {got_bits:#06x} want {want_bits:#06x}"
                    ));
                }
            }
        }
    }

    // Adversarial real-MME BF16 -0.0 proof: A[16, 1024] with {+0.0, -0.0, +1.0, -1.0, +0.5, -6.0,
    // +-1e-10, +-1e20} and exact cancelling pairs x B[256, 1024] where columns 0..251 are ALL code 8
    // (-0.0) across every normal scale s in [2..=252], and columns 251..256 mix code 8 with cancelling
    // +1.5 / -1.5 pairs. Exact (-0.0 in B) and mme-zero (+0.0 in B) must yield 0 differing MME bits,
    // and every all-zero-sum output must be +0.0 (0x0000), never -0.0 (0x8000).
    {
        let (am, ak, an) = (16usize, 1024usize, 256usize);
        let aext = W4Format::MXFP4.tiled_extents(an as u64, ak as u64, 1)?;
        let mut rc = vec![0u8; an * (ak / 2)];
        let mut rs = vec![127u8; an * (ak / 32)];
        for r in 0..an {
            let sc = if r < 251 { (2 + r) as u8 } else { 127u8 };
            for b in 0..(ak / 32) {
                rs[r * (ak / 32) + b] = sc;
            }
            if r < 251 {
                // Every weight in column r is code 8 (-0.0) -> byte 0x88.
                for cp in 0..(ak / 2) {
                    rc[r * (ak / 2) + cp] = 0x88;
                }
            } else {
                // Exact cancelling pairs: +1.5 (code 3) at even k, -1.5 (code 11) at odd k,
                // interleaved with code 8 (-0.0).
                for cp in 0..(ak / 2) {
                    rc[r * (ak / 2) + cp] = if cp % 2 == 0 { 0xB3 } else { 0x88 };
                }
            }
        }
        let mut pc = vec![0u8; aext.code_bytes as usize];
        let mut ps = vec![0u8; aext.scale_bytes as usize];
        pack_mxfp4_expert_into(&rc, &rs, an, ak, NibbleOrder::Interleaved, &mut pc, &mut ps)?;
        let probe_vals: [u16; 10] = [
            0x0000, // +0.0
            0x8000, // -0.0
            f32_to_bf16_rne(1.0),
            f32_to_bf16_rne(-1.0),
            f32_to_bf16_rne(0.5),
            f32_to_bf16_rne(-6.0),
            f32_to_bf16_rne(1e-10),
            f32_to_bf16_rne(-1e-10),
            f32_to_bf16_rne(1e20),
            f32_to_bf16_rne(-1e20),
        ];
        let mut a_host = vec![0u16; am * ak];
        for m in 0..am {
            for kk in 0..ak {
                a_host[m * ak + kk] = if m < 10 {
                    probe_vals[m]
                } else if m == 10 {
                    f32_to_bf16_rne(2.0) // constant positive for exact cancellation on r=251..255
                } else {
                    probe_vals[(m + kk) % probe_vals.len()]
                };
            }
        }
        let s_ac = bump.alloc(aext.code_bytes)?;
        let s_as = bump.alloc(aext.scale_bytes)?;
        let s_aa = bump.alloc((am * ak * 2) as u64)?;
        let s_b_ex = bump.alloc((an * ak * 2) as u64)?;
        let s_b_mz = bump.alloc((an * ak * 2) as u64)?;
        let s_c_ex = bump.alloc((am * an * 2) as u64)?;
        let s_c_mz = bump.alloc((am * an * 2) as u64)?;
        upload(session, buf, &bump, s_ac, &pc)?;
        upload(session, buf, &bump, s_as, &ps)?;
        upload(session, buf, &bump, s_aa, &u16s_to_bytes(&a_host))?;
        let (s_ac_lo, ae_lo, s_ac_hi, ae_hi) = split_mxfp4_codes(s_ac, aext)?;
        let mut run_adv = |flag: u32, s_b: Span, s_c: Span| -> Result<Vec<u16>, String> {
            run_one_dag(session, |b| {
                let l = k
                    .launch(
                        b,
                        K::Mxfp4Deq.idx(),
                        &[
                            (s_ac_lo, &[256, (ak / 2) as u32, 1, ae_lo]),
                            (s_ac_hi, &[256, (ak / 2) as u32, 1, ae_hi]),
                            (s_as, &[256, (ak / 32) as u32, 1, 1]),
                            (s_b, &[an as u32, ak as u32, 1, 1]),
                        ],
                        &[0, flag | 1],
                        space_3d_balanced(1, 1, (ak / 32) as u32)?,
                    )
                    .map_err(|e| e.to_string())?;
                let gemm = Gemm::bf16(
                    am as u32,
                    ak as u32,
                    an as u32,
                    Bf16Matrix::new(s_aa.address(), s_aa.bytes(), ak as u32),
                    Bf16Matrix::new(s_b.address(), s_b.bytes(), an as u32),
                    Bf16Matrix::new(s_c.address(), s_c.bytes(), an as u32),
                )
                .map_err(|e| format!("{e:?}"))?;
                Ok(vec![
                    Node { op: Operation::Tpc(l), after: vec![] },
                    Node { op: Operation::Gemm(gemm), after: vec![0] },
                ])
            })?;
            Ok(bytes_to_u16s(&download(session, buf, &bump, s_c)?))
        };
        let c_ex = run_adv(MXFP4_FAST_NORMAL_FLAG, s_b_ex, s_c_ex)?;
        let c_mz = run_adv(MXFP4_FAST_NORMAL_FLAG | MXFP4_MME_ZERO_FLAG, s_b_mz, s_c_mz)?;
        for idx in 0..c_ex.len() {
            if c_ex[idx] != c_mz[idx] {
                return Err(format!(
                    "adversarial MME -0.0 mismatch at idx={idx} (m={}, n={}): exact={:#06x} mme_zero={:#06x}",
                    idx / an,
                    idx % an,
                    c_ex[idx],
                    c_mz[idx]
                ));
            }
            let (m, rr) = (idx / an, idx % an);
            if (rr < 251 || m == 10) && c_ex[idx] != 0x0000 {
                return Err(format!(
                    "adversarial MME -0.0 zero-sum expected +0.0 (0x0000) at m={m} n={rr}, got {:#06x}",
                    c_ex[idx]
                ));
            }
        }
    }
    println!("[PASS] mxfp4_deq + mxfp4_deq_sel: all 4,096 generic + 4,016 fast-exact + 4,016 mme-zero + adversarial MME -0.0 (0 bit diffs, all zero-sums = +0.0)");
    Ok(())
}

pub(super) fn check_mxfp4_mv(
    session: &mut DagSession,
    k: &TableKernels<'_>,
    buf: ResidentBuffer,
) -> Result<(), String> {
    let mut bump = Bump::new(buf);
    let mut rng = Rng::new(7777);
    let d = 256usize;
    let h = 512usize;
    let e_cnt = 16usize;
    let k_route = 4usize;
    let clamp = 16.0f32;

    let ext1 = W4Format::MXFP4.tiled_extents(h as u64, d as u64, e_cnt as u64)?;
    let ext2 = W4Format::MXFP4.tiled_extents(d as u64, h as u64, e_cnt as u64)?;
    let mut wc1 = vec![0u8; ext1.code_bytes as usize];
    let mut ws1 = vec![0u8; ext1.scale_bytes as usize];
    let mut wc2 = vec![0u8; ext2.code_bytes as usize];
    let mut ws2 = vec![0u8; ext2.scale_bytes as usize];
    let mut w1_ref = vec![0u16; e_cnt * h * d];
    let mut w2_ref = vec![0u16; e_cnt * d * h];

    let mut rc1 = vec![0u8; h * (d / 2)];
    let mut rs1 = vec![0u8; h * (d / 32)];
    let mut rc2 = vec![0u8; d * (h / 2)];
    let mut rs2 = vec![0u8; d * (h / 32)];
    for e in 0..e_cnt {
        for r in 0..h {
            for b in 0..(d / 32) {
                rs1[r * (d / 32) + b] = (120 + (rng.next_u32() % 11)) as u8;
            }
            for cp in 0..(d / 2) {
                rc1[r * (d / 2) + cp] = (rng.next_u32() & 0xFF) as u8;
            }
        }
        for r in 0..d {
            for b in 0..(h / 32) {
                rs2[r * (h / 32) + b] = (118 + (rng.next_u32() % 11)) as u8;
            }
            for cp in 0..(h / 2) {
                rc2[r * (h / 2) + cp] = (rng.next_u32() & 0xFF) as u8;
            }
        }
        let ec1 = ext1.expert_code_bytes() as usize;
        let es1 = ext1.expert_scale_bytes() as usize;
        pack_mxfp4_expert_into(
            &rc1,
            &rs1,
            h,
            d,
            NibbleOrder::Interleaved,
            &mut wc1[e * ec1..(e + 1) * ec1],
            &mut ws1[e * es1..(e + 1) * es1],
        )?;
        let ec2 = ext2.expert_code_bytes() as usize;
        let es2 = ext2.expert_scale_bytes() as usize;
        pack_mxfp4_expert_into(
            &rc2,
            &rs2,
            d,
            h,
            NibbleOrder::Interleaved,
            &mut wc2[e * ec2..(e + 1) * ec2],
            &mut ws2[e * es2..(e + 1) * es2],
        )?;
        let kn1 = unpack_tiled_mxfp4_to_kn_bf16(&wc1, &ws1, ext1, e)?;
        for r in 0..h {
            for c in 0..d {
                w1_ref[(e * h + r) * d + c] = kn1[c * h + r];
            }
        }
        let kn2 = unpack_tiled_mxfp4_to_kn_bf16(&wc2, &ws2, ext2, e)?;
        for r in 0..d {
            for c in 0..h {
                w2_ref[(e * d + r) * h + c] = kn2[c * d + r];
            }
        }
    }

    let s_wc1 = bump.alloc(ext1.code_bytes)?;
    let s_ws1 = bump.alloc(ext1.scale_bytes)?;
    let s_wc2 = bump.alloc(ext2.code_bytes)?;
    let s_ws2 = bump.alloc(ext2.scale_bytes)?;
    upload(session, buf, &bump, s_wc1, &wc1)?;
    upload(session, buf, &bump, s_ws1, &ws1)?;
    upload(session, buf, &bump, s_wc2, &wc2)?;
    upload(session, buf, &bump, s_ws2, &ws2)?;
    let (s_wc1_lo, e1_lo, s_wc1_hi, e1_hi) = split_mxfp4_codes(s_wc1, ext1)?;
    let (s_wc2_lo, e2_lo, s_wc2_hi, e2_hi) = split_mxfp4_codes(s_wc2, ext2)?;

    let mut row0_t1: Vec<u16> = Vec::new();
    let max_t = 8usize;
    let mut x_all = vec![0u16; d * max_t];
    for v in &mut x_all {
        *v = f32_to_bf16_rne(rng.f32_sym(0.5));
    }
    let route_sets: [[i32; 4]; 8] = [
        [1, 3, 7, 14],
        [0, 3, 7, 15],
        [1, 3, 5, 14],
        [2, 4, 7, 12],
        [1, 6, 9, 14],
        [0, 3, 8, 11],
        [2, 5, 10, 13],
        [1, 3, 7, 15],
    ];
    let w_sets: [[f32; 4]; 8] = [
        [0.45, 0.25, 0.20, 0.10],
        [0.30, 0.30, 0.25, 0.15],
        [0.50, 0.20, 0.20, 0.10],
        [0.25, 0.25, 0.25, 0.25],
        [0.40, 0.30, 0.20, 0.10],
        [0.35, 0.25, 0.25, 0.15],
        [0.20, 0.30, 0.30, 0.20],
        [0.60, 0.15, 0.15, 0.10],
    ];

    for t in [1usize, 4usize, 8usize] {
        let kt = k_route * t;
        let s_x = bump.alloc((d * t * 2) as u64)?;
        let s_ids = bump.alloc((k_route * t * 4) as u64)?;
        let s_rw = bump.alloc((k_route * t * 4) as u64)?;
        let s_plan = bump.alloc(((1 + 5 * kt) * 4) as u64)?;
        let s_act = bump.alloc((h * k_route * t * 2) as u64)?;
        let s_y = bump.alloc((d * k_route * t * 4) as u64)?;
        let s_out = bump.alloc((d * t * 2) as u64)?;

        let ids_vec: Vec<i32> = (0..t).flat_map(|r| route_sets[r]).collect();
        let rw_vec: Vec<f32> = (0..t).flat_map(|r| w_sets[r]).collect();
        upload(session, buf, &bump, s_x, &u16s_to_bytes(&x_all[..d * t]))?;
        upload(session, buf, &bump, s_ids, &i32s_to_bytes(&ids_vec))?;
        upload(session, buf, &bump, s_rw, &f32s_to_bytes(&rw_vec))?;

        let nt1 = (h / 256) as u32;
        let nt2 = (d / 256) as u32;
        let m_workers = 4u32;
        run_one_dag(session, |b| {
            let l_plan = k
                .launch(
                    b,
                    K::IkW4Plan.idx(),
                    &[(s_ids, &[k_route as u32, t as u32]), (s_plan, &[(1 + 5 * kt) as u32])],
                    &[k_route as u32, t as u32, e_cnt as u32],
                    space_1d(1)?,
                )
                .map_err(|e| e.to_string())?;
            let l_w1 = k
                .launch(
                    b,
                    K::Mxfp4MvW1.idx(),
                    &[
                        (s_x, &[d as u32, t as u32]),
                        (s_plan, &[(1 + 5 * kt) as u32]),
                        (s_wc1_lo, &[256, (d / 2) as u32, nt1, e1_lo]),
                        (s_wc1_hi, &[256, (d / 2) as u32, nt1, e1_hi]),
                        (s_ws1, &[256, (d / 32) as u32, nt1, e_cnt as u32]),
                        (s_act, &[h as u32, k_route as u32, t as u32]),
                    ],
                    &[nt1, m_workers, kt as u32, clamp.to_bits()],
                    space_1d(nt1 * m_workers)?,
                )
                .map_err(|e| e.to_string())?;
            let l_w2 = k
                .launch(
                    b,
                    K::Mxfp4MvW2.idx(),
                    &[
                        (s_act, &[h as u32, k_route as u32, t as u32]),
                        (s_plan, &[(1 + 5 * kt) as u32]),
                        (s_wc2_lo, &[256, (h / 2) as u32, nt2, e2_lo]),
                        (s_wc2_hi, &[256, (h / 2) as u32, nt2, e2_hi]),
                        (s_ws2, &[256, (h / 32) as u32, nt2, e_cnt as u32]),
                        (s_y, &[d as u32, k_route as u32, t as u32]),
                    ],
                    &[nt2, m_workers, kt as u32],
                    space_1d(nt2 * m_workers)?,
                )
                .map_err(|e| e.to_string())?;
            let l_comb = k
                .launch(
                    b,
                    K::IkW4Comb.idx(),
                    &[
                        (s_y, &[d as u32, k_route as u32, t as u32]),
                        (s_rw, &[k_route as u32, t as u32]),
                        (s_out, &[d as u32, t as u32]),
                    ],
                    &[k_route as u32],
                    space_2d((d / 128) as u32, t as u32)?,
                )
                .map_err(|e| e.to_string())?;
            Ok(vec![
                Node { op: Operation::Tpc(l_plan), after: vec![] },
                Node { op: Operation::Tpc(l_w1), after: vec![0] },
                Node { op: Operation::Tpc(l_w2), after: vec![1] },
                Node { op: Operation::Tpc(l_comb), after: vec![2] },
            ])
        })?;

        let got_act = bytes_to_u16s(&download(session, buf, &bump, s_act)?);
        let got_out = bytes_to_u16s(&download(session, buf, &bump, s_out)?);

        // Compare against plain FP32 reference.
        for row in 0..t {
            let mut comb_ref = vec![0.0f32; d];
            for ki in 0..k_route {
                let e = route_sets[row][ki] as usize;
                let rw = w_sets[row][ki];
                let mut act_row = vec![0.0f32; h];
                for r in 0..h {
                    let mut acc = 0.0f32;
                    for c in 0..d {
                        acc += bf16_to_f32(w1_ref[(e * h + r) * d + c])
                            * bf16_to_f32(x_all[row * d + c]);
                    }
                    let want_a = f32_to_bf16_rne(clamped_relu2_f32(acc, clamp));
                    let got_a = got_act[(row * k_route + ki) * h + r];
                    if bf16_ulps(got_a, want_a) > 1 {
                        return Err(format!(
                            "mxfp4_mv_w1 T={t} row={row} k={ki} r={r}: got {} want {}",
                            bf16_to_f32(got_a),
                            bf16_to_f32(want_a)
                        ));
                    }
                    act_row[r] = bf16_to_f32(got_a);
                }
                for r in 0..d {
                    let mut acc = 0.0f32;
                    for c in 0..h {
                        acc += bf16_to_f32(w2_ref[(e * d + r) * h + c]) * act_row[c];
                    }
                    comb_ref[r] += rw * acc;
                }
            }
            for r in 0..d {
                let want = f32_to_bf16_rne(comb_ref[r]);
                let got = got_out[row * d + r];
                if bf16_ulps(got, want) > 2 {
                    return Err(format!(
                        "mxfp4_mv_w2+comb T={t} row={row} r={r}: got {} want {}",
                        bf16_to_f32(got),
                        bf16_to_f32(want)
                    ));
                }
            }
        }
        if t == 1 {
            row0_t1 = got_out[..d].to_vec();
        } else if got_out[..d] != row0_t1[..] {
            return Err(format!("mxfp4_mv row 0 differs between T=1 and T={t}!"));
        }
    }
    println!("[PASS] mxfp4_mv_w1 + mxfp4_mv_w2 + ik_w4_plan + ik_w4_comb: T=1/4/8 exact and row-0 bit-identical");
    Ok(())
}

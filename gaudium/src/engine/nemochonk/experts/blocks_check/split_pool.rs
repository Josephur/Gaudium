//! Flash 512-expert >2 GiB split-pool verification.

use super::common::*;
use super::*;

/// Real-silicon Evidence A for Flash 422B's > 2 GiB MXFP4 expert pool (`512` experts x `[7168, 1536]`
/// = `2.625 GiB` packed codes) PLUS Step A Flash-shape (`d_lat=1536, d_exp=7168`) Option (a) 48 MiB
/// SRAM-B double-buffer timing (`2 x 21 MiB = 42 MiB`, `P=2, W=2`) and `P=2` vs `P=7` 0-bit proof.
pub(super) fn check_flash_split_pool_over_2gib(
    session: &mut DagSession,
    k: &TableKernels<'_>,
    buf: ResidentBuffer,
    sram: ResidentBuffer,
) -> Result<(), String> {
    use crate::engine::w4::{
        pack_mxfp4_expert_into, unpack_tiled_mxfp4_to_kn_bf16, NibbleOrder, W4Format,
    };
    let mut bump = Bump::new(buf);
    let (n, k_dim, e_cnt) = (7168usize, 1536usize, 512usize);
    let ext = W4Format::MXFP4.tiled_extents(n as u64, k_dim as u64, e_cnt as u64)?;
    assert!(ext.code_bytes > i32::MAX as u64, "Flash pool must exceed 2 GiB");

    let s_codes = bump.alloc(ext.code_bytes)?;
    let s_scales = bump.alloc(ext.scale_bytes)?;
    let (s_lo, e_lo, s_hi, e_hi) = split_mxfp4_codes(s_codes, ext)?;
    let s_who = bump.alloc(CACHE_LINE)?;
    let s_out = bump.alloc((n * k_dim * 2 * 2) as u64)?;

    let ec = ext.expert_code_bytes() as usize;
    let es = ext.expert_scale_bytes() as usize;
    let mut rc = vec![0u8; n * (k_dim / 2)];
    let mut rs = vec![0u8; n * (k_dim / 32)];
    let mut pc0 = vec![0u8; ec];
    let mut ps0 = vec![0u8; es];
    let mut pc511 = vec![0u8; ec];
    let mut ps511 = vec![0u8; es];

    for (tag, dst_c, dst_s) in [(0u8, &mut pc0, &mut ps0), (137u8, &mut pc511, &mut ps511)] {
        for r in 0..n {
            for b in 0..(k_dim / 32) {
                // Keep scales in [64, 191] (realistic model range, exercises 5-op fast-LUT path).
                rs[r * (k_dim / 32) + b] = (64 + ((r.wrapping_mul(3) + b.wrapping_mul(7) + tag as usize) & 127)) as u8;
            }
            for cp in 0..(k_dim / 2) {
                rc[r * (k_dim / 2) + cp] = ((r + cp.wrapping_mul(5) + tag as usize) & 0xFF) as u8;
            }
        }
        pack_mxfp4_expert_into(&rc, &rs, n, k_dim, NibbleOrder::Interleaved, dst_c, dst_s)?;
    }

    // Upload expert 0 at offset 0 and expert 511 at byte offset 511 * ec (~2.620 GiB > 2 GiB!),
    // plus populate experts 1..20 (lo) and 492..511 (hi) for realistic Flash U=10 / U=40 SRAM-B timing.
    for e in 0..20usize {
        direct_load::upload(session, buf, bump.offset(s_codes) + (e as u64) * ec as u64, &pc0)
            .map_err(|e| e.to_string())?;
        direct_load::upload(session, buf, bump.offset(s_scales) + (e as u64) * es as u64, &ps0)
            .map_err(|e| e.to_string())?;
    }
    for e in 492..512usize {
        direct_load::upload(session, buf, bump.offset(s_codes) + (e as u64) * ec as u64, &pc511)
            .map_err(|e| e.to_string())?;
        direct_load::upload(session, buf, bump.offset(s_scales) + (e as u64) * es as u64, &ps511)
            .map_err(|e| e.to_string())?;
    }
    upload(session, buf, &bump, s_who.subspan(0, 8).map_err(|e| e.to_string())?, &i32s_to_bytes(&[0, 511]))?;

    let nt = (n / 256) as u32;
    let nblk = (k_dim / 32) as u32;
    run_one_dag(session, |b| {
        let l = k
            .launch(
                b,
                K::Mxfp4DeqSel.idx(),
                &[
                    (s_lo, &[256, (k_dim / 2) as u32, nt, e_lo]),
                    (s_hi, &[256, (k_dim / 2) as u32, nt, e_hi]),
                    (s_scales, &[256, nblk, nt, e_cnt as u32]),
                    (s_who.subspan(0, 8).map_err(|e| e.to_string())?, &[2]),
                    (s_out, &[n as u32, k_dim as u32, 2, 1]),
                ],
                &[1],
                space_3d_balanced(nt, 2, nblk)?,
            )
            .map_err(|e| e.to_string())?;
        Ok(vec![Node { op: Operation::Tpc(l), after: vec![] }])
    })?;

    let got = bytes_to_u16s(&download(session, buf, &bump, s_out)?);
    let ext1 = W4Format::MXFP4.tiled_extents(n as u64, k_dim as u64, 1)?;
    let want0 = unpack_tiled_mxfp4_to_kn_bf16(&pc0, &ps0, ext1, 0)?;
    let want511 = unpack_tiled_mxfp4_to_kn_bf16(&pc511, &ps511, ext1, 0)?;
    if got[..n * k_dim] != want0[..] {
        return Err("Flash 2.625 GiB split-pool expert 0 (codes_lo) bit mismatch!".into());
    }
    if got[n * k_dim..] != want511[..] {
        return Err("Flash 2.625 GiB split-pool expert 511 (codes_hi > 2 GiB) bit mismatch!".into());
    }
    println!(
        "[PASS] Flash 2.625 GiB MXFP4 split-pool (512 x [7168x1536], e=0 in codes_lo & e=511 past 2 GiB in codes_hi): 0 bit errors"
    );

    // Verify Flash w1 piece-split 0-bit identity: P=2 (2 x 3584 cols) == P=7 (7 x 1024 cols) in SRAM!
    let s_fx = bump.alloc((k_dim * 2) as u64)?;
    let x_vec: Vec<u16> = (0..k_dim)
        .map(|i| f32_to_bf16_rne(((i as i32 * 31) % 201 - 100) as f32 * 0.01))
        .collect();
    upload(session, buf, &bump, s_fx, &u16s_to_bytes(&x_vec))?;
    let s_h_p2 = bump.alloc((n * 2) as u64)?;
    let s_h_p7 = bump.alloc((n * 2) as u64)?;
    let s_who1 = bump.alloc(CACHE_LINE)?;
    upload(session, buf, &bump, s_who1.subspan(0, 4).map_err(|e| e.to_string())?, &i32s_to_bytes(&[511]))?;
    let sram_span = sram.span();
    let sram_21_0 = sram_span.subspan(0, 21 << 20).map_err(|e| e.to_string())?;
    let sram_21_1 = sram_span.subspan(21 << 20, 21 << 20).map_err(|e| e.to_string())?;

    for (pieces, s_dst) in [(2u32, s_h_p2), (7u32, s_h_p7)] {
        let p_n = (n as u32) / pieces;
        let p_bytes = u64::from(p_n) * u64::from(k_dim as u32) * 2;
        let tp = nt / pieces;
        for q in 0..pieces {
            let p_packed = MXFP4_FAST_NORMAL_FLAG | pieces | ((q + 1) << 16);
            let sram_p = sram_21_0.subspan(0, p_bytes).map_err(|e| e.to_string())?;
            let c_p = s_dst
                .subspan(u64::from(q * p_n) * 2, u64::from(p_n) * 2)
                .map_err(|e| e.to_string())?;
            run_one_dag(session, |b| {
                let l = k
                    .launch(
                        b,
                        K::Mxfp4DeqSel.idx(),
                        &[
                            (s_lo, &[256, (k_dim / 2) as u32, nt, e_lo]),
                            (s_hi, &[256, (k_dim / 2) as u32, nt, e_hi]),
                            (s_scales, &[256, nblk, nt, e_cnt as u32]),
                            (s_who1.subspan(0, 4).map_err(|e| e.to_string())?, &[1]),
                            (sram_p, &[p_n, k_dim as u32, 1, 1]),
                        ],
                        &[p_packed],
                        space_3d_balanced(tp, 1, nblk)?,
                    )
                    .map_err(|e| e.to_string())?;
                let g = Gemm::bf16(
                    1,
                    k_dim as u32,
                    p_n,
                    Bf16Matrix::new(s_fx.address(), s_fx.bytes(), k_dim as u32),
                    Bf16Matrix::new(sram_p.address(), sram_p.bytes(), p_n),
                    Bf16Matrix::new(c_p.address(), c_p.bytes(), p_n),
                )
                .map_err(|e| format!("flash p={pieces} q={q}: {e:?}"))?;
                Ok(vec![
                    Node { op: Operation::Tpc(l), after: vec![] },
                    Node { op: Operation::Gemm(g), after: vec![0] },
                ])
            })?;
        }
    }
    let got_p2 = bytes_to_u16s(&download(session, buf, &bump, s_h_p2)?);
    let got_p7 = bytes_to_u16s(&download(session, buf, &bump, s_h_p7)?);
    if got_p2 != got_p7 {
        return Err("Flash w1 piece-split P=2 vs P=7 produced differing bits!".into());
    }
    println!("[PASS] Flash w1 [7168x1536] SRAM-B piece-split P=2 (3584 cols) == P=7 (1024 cols): 0 differing bits");

    // Step A3: Real-silicon Flash-shape (d_lat=1536, d_exp=7168) Option (a) 48 MiB SRAM-B timing
    // (`2 x 21 MiB = 42 MiB`, `P=2, W=2`) for U=10 (T=1) and U=40 (T=4), full w1 -> relu2 -> w2!
    let w2_e_cnt = 40usize;
    let ext2 = W4Format::MXFP4.tiled_extents(k_dim as u64, n as u64, w2_e_cnt as u64)?;
    let s_w2_codes = bump.alloc(ext2.code_bytes)?;
    let s_w2_scales = bump.alloc(ext2.scale_bytes)?;
    upload(session, buf, &bump, s_w2_scales, &vec![127u8; ext2.scale_bytes as usize])?;
    let (s_w2_lo, e2_lo, s_w2_hi, e2_hi) = split_mxfp4_codes(s_w2_codes, ext2)?;
    let nt2 = (k_dim / 256) as u32;
    let nblk2 = (n / 32) as u32;

    println!("\n=== Step A3: Flash-Shape [1536 -> 7168 -> 1536] Option (a) 48 MiB SRAM-B (2 x 21 MiB, P=2, W=2) ===");
    for (tag, u_cnt) in [("T=1 (U=10)", 10usize), ("T=4 (U=40)", 40usize)] {
        let wave_w = 2usize;
        let n_waves = u_cnt / wave_w;
        // Alternate experts from lo (0..20) and hi (492..512) for w1, and 0..u_cnt for w2.
        let mut w1_who_spans = Vec::with_capacity(n_waves);
        let mut w2_who_spans = Vec::with_capacity(n_waves);
        for w in 0..n_waves {
            let sw1 = bump.alloc(CACHE_LINE)?;
            let sw2 = bump.alloc(CACHE_LINE)?;
            let e0 = if w % 2 == 0 { (w * 2) as i32 } else { (492 + ((w * 2) % 20)) as i32 };
            let e1 = e0 + 1;
            upload(session, buf, &bump, sw1.subspan(0, 8).map_err(|e| e.to_string())?, &i32s_to_bytes(&[e0, e1]))?;
            upload(
                session,
                buf,
                &bump,
                sw2.subspan(0, 8).map_err(|e| e.to_string())?,
                &i32s_to_bytes(&[(w * 2) as i32, (w * 2 + 1) as i32]),
            )?;
            w1_who_spans.push(sw1.subspan(0, 8).map_err(|e| e.to_string())?);
            w2_who_spans.push(sw2.subspan(0, 8).map_err(|e| e.to_string())?);
        }
        let s_fh = bump.alloc((n * u_cnt * 2) as u64)?;
        let s_fa = bump.alloc((n * u_cnt * 2) as u64)?;
        let s_fy = bump.alloc((k_dim * u_cnt * 2) as u64)?;
        let p1_n = (n / 2) as u32; // 3584
        let p2_n = (k_dim / 2) as u32; // 768
        let p1_bytes = u64::from(p1_n) * u64::from(k_dim as u32) * 2; // 10.5 MiB
        let p2_bytes = u64::from(p2_n) * u64::from(n as u32) * 2; // 10.5 MiB
        assert_eq!(p1_bytes, p2_bytes);
        assert_eq!(p1_bytes * 2, 21 << 20);

        let banks = [sram_21_0, sram_21_1];
        let us = time_reused_dag_us(session, &banks, |b| {
            let launcher = SessionLauncher { binder: b, kernels: k };
            let mut nodes: Vec<Node> = Vec::new();
            let mut prev_readers: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
            let mut relu_done = vec![0usize; u_cnt];
            let mut slot_step = 0usize;

            // w1: for each wave of W=2 experts, unpack piece q=0 and q=1 into alternating 21 MiB SRAM banks.
            for w in 0..n_waves {
                let mut g1_done = [Vec::new(), Vec::new()];
                for q in 0..2u32 {
                    let slot = slot_step & 1;
                    slot_step += 1;
                    let deq_id = nodes.len();
                    let l = launcher.launch(
                        K::Mxfp4DeqSel,
                        &[
                            (s_lo, &[256, (k_dim / 2) as u32, nt, e_lo]),
                            (s_hi, &[256, (k_dim / 2) as u32, nt, e_hi]),
                            (s_scales, &[256, nblk, nt, e_cnt as u32]),
                            (w1_who_spans[w], &[2]),
                            (banks[slot], &[p1_n, k_dim as u32, 2, 1]),
                        ],
                        &[MXFP4_FAST_NORMAL_FLAG | 2u32 | ((q + 1) << 16)],
                        space_3d_balanced(nt / 2, 2, nblk)?,
                    )?;
                    nodes.push(Node { op: Operation::Tpc(l), after: std::mem::take(&mut prev_readers[slot]) });
                    let mut readers = Vec::with_capacity(2);
                    for j in 0..2usize {
                        let eidx = w * 2 + j;
                        let b_sub = banks[slot]
                            .subspan((j as u64) * p1_bytes, p1_bytes)
                            .map_err(|e| e.to_string())?;
                        let c_sub = s_fh
                            .subspan(((eidx * n + (q as usize) * (p1_n as usize)) * 2) as u64, u64::from(p1_n) * 2)
                            .map_err(|e| e.to_string())?;
                        let g = Gemm::bf16(
                            1,
                            k_dim as u32,
                            p1_n,
                            Bf16Matrix::new(s_fx.address(), s_fx.bytes(), k_dim as u32),
                            Bf16Matrix::new(b_sub.address(), b_sub.bytes(), p1_n),
                            Bf16Matrix::new(c_sub.address(), c_sub.bytes(), p1_n),
                        )
                        .map_err(|e| format!("flash w1 g: {e:?}"))?;
                        let gid = nodes.len();
                        nodes.push(Node { op: Operation::Gemm(g), after: vec![deq_id] });
                        readers.push(gid);
                        g1_done[j].push(gid);
                    }
                    prev_readers[slot] = readers;
                }
                for j in 0..2usize {
                    let eidx = w * 2 + j;
                    let h_sub = s_fh
                        .subspan((eidx * n * 2) as u64, (n * 2) as u64)
                        .map_err(|e| e.to_string())?;
                    let a_sub = s_fa
                        .subspan((eidx * n * 2) as u64, (n * 2) as u64)
                        .map_err(|e| e.to_string())?;
                    let la = launcher.launch(
                        K::NcRelu2,
                        &[(h_sub, &[n as u32, 1]), (a_sub, &[n as u32, 1])],
                        &[16.0f32.to_bits()],
                        space_2d((n / 128) as u32, 1)?,
                    )?;
                    let rid = nodes.len();
                    nodes.push(Node { op: Operation::Tpc(la), after: g1_done[j].clone() });
                    relu_done[eidx] = rid;
                }
            }
            // w2: continue seamlessly into the same 2 x 21 MiB SRAM banks (zero bubble!).
            for w in 0..n_waves {
                for q in 0..2u32 {
                    let slot = slot_step & 1;
                    slot_step += 1;
                    let deq_id = nodes.len();
                    let l = launcher.launch(
                        K::Mxfp4DeqSel,
                        &[
                            (s_w2_lo, &[256, (n / 2) as u32, nt2, e2_lo]),
                            (s_w2_hi, &[256, (n / 2) as u32, nt2, e2_hi]),
                            (s_w2_scales, &[256, nblk2, nt2, w2_e_cnt as u32]),
                            (w2_who_spans[w], &[2]),
                            (banks[slot], &[p2_n, n as u32, 2, 1]),
                        ],
                        &[MXFP4_FAST_NORMAL_FLAG | 2u32 | ((q + 1) << 16)],
                        space_3d_balanced(nt2 / 2, 2, nblk2)?,
                    )?;
                    nodes.push(Node { op: Operation::Tpc(l), after: std::mem::take(&mut prev_readers[slot]) });
                    let mut readers = Vec::with_capacity(2);
                    for j in 0..2usize {
                        let eidx = w * 2 + j;
                        let a_sub = s_fa
                            .subspan((eidx * n * 2) as u64, (n * 2) as u64)
                            .map_err(|e| e.to_string())?;
                        let b_sub = banks[slot]
                            .subspan((j as u64) * p2_bytes, p2_bytes)
                            .map_err(|e| e.to_string())?;
                        let c_sub = s_fy
                            .subspan(((eidx * k_dim + (q as usize) * (p2_n as usize)) * 2) as u64, u64::from(p2_n) * 2)
                            .map_err(|e| e.to_string())?;
                        let g = Gemm::bf16(
                            1,
                            n as u32,
                            p2_n,
                            Bf16Matrix::new(a_sub.address(), a_sub.bytes(), n as u32),
                            Bf16Matrix::new(b_sub.address(), b_sub.bytes(), p2_n),
                            Bf16Matrix::new(c_sub.address(), c_sub.bytes(), p2_n),
                        )
                        .map_err(|e| format!("flash w2 g: {e:?}"))?;
                        let gid = nodes.len();
                        nodes.push(Node { op: Operation::Gemm(g), after: vec![deq_id, relu_done[eidx]] });
                        readers.push(gid);
                    }
                    prev_readers[slot] = readers;
                }
            }
            Ok(nodes)
        })?;
        let packed_bytes = (u_cnt as u64) * (ext.expert_code_bytes() + ext.expert_scale_bytes() + ext2.expert_code_bytes() + ext2.expert_scale_bytes());
        let gbps = (packed_bytes as f64) / (us * 1e3);
        println!(
            "  Flash Option (a) SRAM-B {tag}: experts(w1+relu2+w2) = {us:7.1} us ({gbps:6.1} GB/s = {:4.1}% peak on {:.2} MiB packed HBM)",
            100.0 * gbps / GAUDI2_PEAK_HBM_GBPS,
            packed_bytes as f64 / (1024.0 * 1024.0)
        );
    }
    Ok(())
}


//! The time of each kernel on Nano and Flash shapes, and the qualification of the first MXFP4 step.
use super::*;

pub(super) fn bench_kernels(
    session: &mut DagSession,
    k: &TableKernels<'_>,
    buf: ResidentBuffer,
) -> Result<(), String> {
    println!("\n=== Real Gaudi 2 Per-Kernel Timings (streamed (t40-t8)/32, launch-free) ===");

    // 1) mxfp4_deq & mxfp4_deq_sel (Nano w1 [4096, 768] & w2 [768, 4096], Flash w1 [7168, 1536])
    for (label, n, k_dim, u_cnt) in [
        ("Nano w1 1e  [4096x768]", 4096usize, 768usize, 1usize),
        ("Nano w1 10e [4096x768]", 4096, 768, 10),
        ("Nano w2 10e [768x4096]", 768, 4096, 10),
        ("Flash w1 1e [7168x1536]", 7168, 1536, 1),
        ("Flash w1 10e[7168x1536]", 7168, 1536, 10),
    ] {
        let mut bump = Bump::new(buf);
        let ext = W4Format::MXFP4.tiled_extents(n as u64, k_dim as u64, u_cnt as u64)?;
        let s_c = bump.alloc(ext.code_bytes)?;
        let s_s = bump.alloc(ext.scale_bytes)?;
        let s_who = bump.alloc((u_cnt * 4) as u64)?;
        let s_out = bump.alloc((n * k_dim * u_cnt * 2) as u64)?;
        let who: Vec<i32> = (0..u_cnt as i32).collect();
        upload(session, buf, &bump, s_who, &i32s_to_bytes(&who))?;
        upload(session, buf, &bump, s_s, &vec![127u8; ext.scale_bytes as usize])?;
        let (s_c_lo, e_lo, s_c_hi, e_hi) = split_mxfp4_codes(s_c, ext)?;
        let nt = (n / 256) as u32;
        let nblk = (k_dim / 32) as u32;
        let bytes_rw = ext.total_bytes + s_out.bytes();
        let dag_deq = session
            .prepare(|b| {
                let l = k
                    .launch(
                        b,
                        K::Mxfp4Deq.idx(),
                        &[
                            (s_c_lo, &[256, (k_dim / 2) as u32, nt, e_lo]),
                            (s_c_hi, &[256, (k_dim / 2) as u32, nt, e_hi]),
                            (s_s, &[256, nblk, nt, u_cnt as u32]),
                            (s_out, &[n as u32, k_dim as u32, u_cnt as u32, 1]),
                        ],
                        &[0, 1 | MXFP4_FAST_NORMAL_FLAG],
                        space_3d_balanced(nt, u_cnt as u32, nblk).unwrap(),
                    )
                    .map_err(|_| g2cf_exec::packets::PacketError::Job)?;
                Ok(vec![Node { op: Operation::Tpc(l), after: vec![] }])
            })
            .map_err(|e| e.to_string())?;
        let us = time_dag_us(session, &dag_deq)?;
        session.release(dag_deq).map_err(|e| e.to_string())?;
        let gbps = (bytes_rw as f64) / (us * 1e3);
        println!(
            "  mxfp4_deq     {label:24} : {us:7.1} us  ({gbps:6.1} GB/s HBM, {:.2} MiB RW)",
            bytes_rw as f64 / (1024.0 * 1024.0)
        );
    }

    // 2) mxfp4_mv_w1 & mxfp4_mv_w2 (Nano [4096, 768], K=10, T=1, 4, 8 and Flash [7168, 1536], T=1, 4)
    for (label, d_lat, d_exp, t, m_w1, m_w2) in [
        ("Nano  T=1 K=10", 768usize, 4096usize, 1usize, 3u32, 8u32),
        ("Nano  T=4 K=10", 768, 4096, 4, 3, 8),
        ("Nano  T=8 K=10", 768, 4096, 8, 3, 8),
        ("Flash T=1 K=10", 1536, 7168, 1, 2, 4),
        ("Flash T=4 K=10", 1536, 7168, 4, 2, 4),
    ] {
        let mut bump = Bump::new(buf);
        let k_route = 10usize;
        let e_cnt = (k_route * t).min(64);
        let kt = k_route * t;
        let ext1 = W4Format::MXFP4.tiled_extents(d_exp as u64, d_lat as u64, e_cnt as u64)?;
        let ext2 = W4Format::MXFP4.tiled_extents(d_lat as u64, d_exp as u64, e_cnt as u64)?;
        let s_wc1 = bump.alloc(ext1.code_bytes)?;
        let s_ws1 = bump.alloc(ext1.scale_bytes)?;
        let s_wc2 = bump.alloc(ext2.code_bytes)?;
        let s_ws2 = bump.alloc(ext2.scale_bytes)?;
        let s_x = bump.alloc((d_lat * t * 2) as u64)?;
        let s_ids = bump.alloc((kt * 4) as u64)?;
        let s_plan = bump.alloc(((1 + 5 * kt) * 4) as u64)?;
        let s_act = bump.alloc((d_exp * kt * 2) as u64)?;
        let s_y = bump.alloc((d_lat * kt * 4) as u64)?;
        // Worst-case all-distinct experts up to e_cnt (typical for E=512 at T=1..4)
        let ids: Vec<i32> = (0..kt).map(|i| (i % e_cnt) as i32).collect();
        upload(session, buf, &bump, s_ids, &i32s_to_bytes(&ids))?;
        upload(session, buf, &bump, s_ws1, &vec![127u8; ext1.scale_bytes as usize])?;
        upload(session, buf, &bump, s_ws2, &vec![127u8; ext2.scale_bytes as usize])?;
        run_one_dag(session, |b| {
            let l = k
                .launch(
                    b,
                    K::IkW4Plan.idx(),
                    &[(s_ids, &[k_route as u32, t as u32]), (s_plan, &[(1 + 5 * kt) as u32])],
                    &[k_route as u32, t as u32, e_cnt as u32],
                    space_1d(1)?,
                )
                .map_err(|e| e.to_string())?;
            Ok(vec![Node { op: Operation::Tpc(l), after: vec![] }])
        })?;
        let (s_wc1_lo, e1_lo, s_wc1_hi, e1_hi) = split_mxfp4_codes(s_wc1, ext1)?;
        let (s_wc2_lo, e2_lo, s_wc2_hi, e2_hi) = split_mxfp4_codes(s_wc2, ext2)?;
        let nt1 = (d_exp / 256) as u32;
        let nt2 = (d_lat / 256) as u32;
        let dag_w1 = session
            .prepare(|b| {
                let l = k
                    .launch(
                        b,
                        K::Mxfp4MvW1.idx(),
                        &[
                            (s_x, &[d_lat as u32, t as u32]),
                            (s_plan, &[(1 + 5 * kt) as u32]),
                            (s_wc1_lo, &[256, (d_lat / 2) as u32, nt1, e1_lo]),
                            (s_wc1_hi, &[256, (d_lat / 2) as u32, nt1, e1_hi]),
                            (s_ws1, &[256, (d_lat / 32) as u32, nt1, e_cnt as u32]),
                            (s_act, &[d_exp as u32, k_route as u32, t as u32]),
                        ],
                        &[nt1, m_w1, (kt as u32) | MXFP4_FAST_NORMAL_FLAG, 16.0f32.to_bits()],
                        space_1d(nt1 * m_w1).unwrap(),
                    )
                    .map_err(|_| g2cf_exec::packets::PacketError::Job)?;
                Ok(vec![Node { op: Operation::Tpc(l), after: vec![] }])
            })
            .map_err(|e| e.to_string())?;
        let us_w1 = time_dag_us(session, &dag_w1)?;
        session.release(dag_w1).map_err(|e| e.to_string())?;

        let dag_w2 = session
            .prepare(|b| {
                let l = k
                    .launch(
                        b,
                        K::Mxfp4MvW2.idx(),
                        &[
                            (s_act, &[d_exp as u32, k_route as u32, t as u32]),
                            (s_plan, &[(1 + 5 * kt) as u32]),
                            (s_wc2_lo, &[256, (d_exp / 2) as u32, nt2, e2_lo]),
                            (s_wc2_hi, &[256, (d_exp / 2) as u32, nt2, e2_hi]),
                            (s_ws2, &[256, (d_exp / 32) as u32, nt2, e_cnt as u32]),
                            (s_y, &[d_lat as u32, k_route as u32, t as u32]),
                        ],
                        &[nt2, m_w2, (kt as u32) | MXFP4_FAST_NORMAL_FLAG],
                        space_1d(nt2 * m_w2).unwrap(),
                    )
                    .map_err(|_| g2cf_exec::packets::PacketError::Job)?;
                Ok(vec![Node { op: Operation::Tpc(l), after: vec![] }])
            })
            .map_err(|e| e.to_string())?;
        let us_w2 = time_dag_us(session, &dag_w2)?;
        session.release(dag_w2).map_err(|e| e.to_string())?;
        let w1_gbps = (ext1.total_bytes as f64) / (us_w1 * 1e3);
        let w2_gbps = (ext2.total_bytes as f64) / (us_w2 * 1e3);
        println!(
            "  mxfp4_mv      {label:24} : w1={us_w1:7.1} us ({w1_gbps:6.1} GB/s), w2={us_w2:7.1} us ({w2_gbps:6.1} GB/s), sum={:7.1} us ({e_cnt} unique experts)",
            us_w1 + us_w2
        );
    }

    // 3) nc_route & nc_route_p
    for t in [1usize, 8, 64, 512] {
        let mut bump = Bump::new(buf);
        let s_lg = bump.alloc((512 * t * 4) as u64)?;
        let s_bs = bump.alloc(512 * 4)?;
        let s_ids = bump.alloc((10 * t * 4) as u64)?;
        let s_w = bump.alloc((10 * t * 4) as u64)?;
        let dag = session
            .prepare(|b| {
                let l = k
                    .launch(
                        b,
                        K::NcRoute.idx(),
                        &[
                            (s_lg, &[512, t as u32]),
                            (s_bs, &[512]),
                            (s_ids, &[10, t as u32]),
                            (s_w, &[10, t as u32]),
                        ],
                        &[10, 3.16f32.to_bits(), 0],
                        space_1d(t as u32).unwrap(),
                    )
                    .map_err(|_| g2cf_exec::packets::PacketError::Job)?;
                Ok(vec![Node { op: Operation::Tpc(l), after: vec![] }])
            })
            .map_err(|e| e.to_string())?;
        let us = time_dag_us(session, &dag)?;
        session.release(dag).map_err(|e| e.to_string())?;
        println!("  nc_route      E=512 K=10 T={t:<4}          : {us:7.1} us");
        if t == 1 {
            let s_pl = bump.alloc(51 * 4)?;
            let dag_p = session
                .prepare(|b| {
                    let l = k
                        .launch(
                            b,
                            K::NcRouteP.idx(),
                            &[(s_lg, &[512, 1]), (s_bs, &[512]), (s_pl, &[51]), (s_w, &[10, 1])],
                            &[10, 3.16f32.to_bits(), 0],
                            space_1d(1).unwrap(),
                        )
                        .map_err(|_| g2cf_exec::packets::PacketError::Job)?;
                    Ok(vec![Node { op: Operation::Tpc(l), after: vec![] }])
                })
                .map_err(|e| e.to_string())?;
            let us_p = time_dag_us(session, &dag_p)?;
            session.release(dag_p).map_err(|e| e.to_string())?;
            println!("  nc_route_p    E=512 K=10 T=1             : {us_p:7.1} us");
        }
    }

    // 4) nc_relu2 & nc_wres_{init,read_norm,write,write2} on Nano (3072) & Flash (5632)
    for (tag, h, d_ff) in [("Nano ", 3072usize, 12288usize), ("Flash", 5632, 22528)] {
        for t in [1usize, 8, 64, 512] {
            let mut bump = Bump::new(buf);
            let s_ff0 = bump.alloc((d_ff * t * 2) as u64)?;
            let s_ff1 = bump.alloc((d_ff * t * 2) as u64)?;
            let s_emb = bump.alloc((h * t * 2) as u64)?;
            let s_st0 = bump.alloc((h * 3 * t * 2) as u64)?;
            let s_st1 = bump.alloc((h * 3 * t * 2) as u64)?;
            let s_u1 = bump.alloc((h * t * 2) as u64)?;
            let s_u2 = bump.alloc((h * t * 2) as u64)?;
            let s_lg3 = bump.alloc(12)?;
            let s_ret = bump.alloc(12)?;
            let s_nw = bump.alloc((h * 2) as u64)?;
            let s_rn = bump.alloc((h * t * 2) as u64)?;

            let dag_r = session
                .prepare(|b| {
                    let l = k
                        .launch(
                            b,
                            K::NcRelu2.idx(),
                            &[(s_ff0, &[d_ff as u32, t as u32]), (s_ff1, &[d_ff as u32, t as u32])],
                            &[16.0f32.to_bits()],
                            space_2d((d_ff / 128) as u32, t as u32).unwrap(),
                        )
                        .map_err(|_| g2cf_exec::packets::PacketError::Job)?;
                    Ok(vec![Node { op: Operation::Tpc(l), after: vec![] }])
                })
                .map_err(|e| e.to_string())?;
            let us_relu = time_dag_us(session, &dag_r)?;
            session.release(dag_r).map_err(|e| e.to_string())?;

            let dag_i = session
                .prepare(|b| {
                    let l = k
                        .launch(
                            b,
                            K::NcWresInit.idx(),
                            &[(s_emb, &[h as u32, t as u32]), (s_st0, &[h as u32, 3, t as u32])],
                            &[],
                            space_2d((h / 128) as u32, t as u32).unwrap(),
                        )
                        .map_err(|_| g2cf_exec::packets::PacketError::Job)?;
                    Ok(vec![Node { op: Operation::Tpc(l), after: vec![] }])
                })
                .map_err(|e| e.to_string())?;
            let us_init = time_dag_us(session, &dag_i)?;
            session.release(dag_i).map_err(|e| e.to_string())?;

            let dag_rn = session
                .prepare(|b| {
                    let l = k
                        .launch(
                            b,
                            K::NcWresReadNorm.idx(),
                            &[
                                (s_st0, &[h as u32, 3, t as u32]),
                                (s_lg3, &[3]),
                                (s_nw, &[h as u32]),
                                (s_rn, &[h as u32, t as u32]),
                            ],
                            &[1e-5f32.to_bits()],
                            space_1d(t as u32).unwrap(),
                        )
                        .map_err(|_| g2cf_exec::packets::PacketError::Job)?;
                    Ok(vec![Node { op: Operation::Tpc(l), after: vec![] }])
                })
                .map_err(|e| e.to_string())?;
            let us_rn = time_dag_us(session, &dag_rn)?;
            session.release(dag_rn).map_err(|e| e.to_string())?;

            let dag_w = session
                .prepare(|b| {
                    let l = k
                        .launch(
                            b,
                            K::NcWresWrite.idx(),
                            &[
                                (s_st0, &[h as u32, 3, t as u32]),
                                (s_u1, &[h as u32, t as u32]),
                                (s_lg3, &[3]),
                                (s_ret, &[3]),
                                (s_st1, &[h as u32, 3, t as u32]),
                            ],
                            &[0.1f32.to_bits()],
                            space_2d((h / 128) as u32, t as u32).unwrap(),
                        )
                        .map_err(|_| g2cf_exec::packets::PacketError::Job)?;
                    Ok(vec![Node { op: Operation::Tpc(l), after: vec![] }])
                })
                .map_err(|e| e.to_string())?;
            let us_w = time_dag_us(session, &dag_w)?;
            session.release(dag_w).map_err(|e| e.to_string())?;

            let dag_w2 = session
                .prepare(|b| {
                    let l = k
                        .launch(
                            b,
                            K::NcWresWrite2.idx(),
                            &[
                                (s_st0, &[h as u32, 3, t as u32]),
                                (s_u1, &[h as u32, t as u32]),
                                (s_u2, &[h as u32, t as u32]),
                                (s_lg3, &[3]),
                                (s_ret, &[3]),
                                (s_st1, &[h as u32, 3, t as u32]),
                            ],
                            &[0.1f32.to_bits()],
                            space_2d((h / 128) as u32, t as u32).unwrap(),
                        )
                        .map_err(|_| g2cf_exec::packets::PacketError::Job)?;
                    Ok(vec![Node { op: Operation::Tpc(l), after: vec![] }])
                })
                .map_err(|e| e.to_string())?;
            let us_w2 = time_dag_us(session, &dag_w2)?;
            session.release(dag_w2).map_err(|e| e.to_string())?;

            println!(
                "  {tag} T={t:<4} : relu2={us_relu:6.1} us, wres_init={us_init:5.1} us, wres_read_norm={us_rn:6.1} us, wres_write={us_w:6.1} us, wres_write2={us_w2:6.1} us"
            );
        }
    }
    Ok(())
}

/// Step 1 real-silicon MXFP4 qualification on BOTH Nano AND Flash checkpoints:
/// 1. Scans EVERY scale byte of ALL 512 experts (`w1` and `w2`) in the first MoE block of Nano and Flash.
/// 2. Tests all 16 E2M1 codes x all occurring scales in each file on real silicon (`fast-exact` vs host
///    reference = 0 bit diffs; `mme-zero` vs `fast-exact` after real MME BF16 GEMM = 0 bit diffs).
/// 3. Loads 10 real experts (`[0, 1, 2, 127, 255, 256, 384, 509, 510, 511]`) at their true expert indices
///    in a full 512-expert-sized split pool (exercising real >2 GiB HBM offsets on Flash's 2.625 GiB pool)
///    and verifies 0 differing bits between `fast-exact` and `mme-zero` across real MME BF16 `w1` & `w2`
///    at `T=1` and `T=4`.
pub(super) fn run_mxfp4_step1_qual(
    kernels_dir: &Path,
    nano_dir: &Path,
    flash_dir: &Path,
    h6_path: &Path,
) -> Result<(), String> {
    let _grant = direct_owner::acquire(None)?;
    let live = LiveReporter::for_active_device(nano_dir);
    live.set_phase("loading", "nc-direct-check mxfp4-qual (Nano + Flash)");

    let h6_bytes = direct_load::load_h6(h6_path).map_err(|e| e.to_string())?;
    let texts = TableTexts::load(&DEFS, kernels_dir).map_err(|e| e.to_string())?;

    // 4.0 GiB HBM arena holds Flash's full 2.625 GiB split-pool (codes_lo + codes_hi) + scales + MME scratch.
    let config = direct_owner::stock_config(4200u64 << 20)?;
    let mut session =
        DagSession::open_stock_sram(config).map_err(|e| format!("open stock SRAM session: {e}"))?;
    let res = (|| -> Result<(), String> {
        session
            .install_h6(
                &Coefficients::verify(H6_VERSION, &h6_bytes)
                    .map_err(|e| format!("verify H6: {e}"))?,
            )
            .map_err(|e| format!("install H6: {e}"))?;
        let k = texts.stage(&mut session).map_err(|e| e.to_string())?;
        let buf = session
            .alloc_hbm_aligned(3900u64 << 20, 4096)
            .map_err(|e| format!("alloc 3.9 GiB HBM: {e}"))?;

        check_mxfp4_deq(&mut session, &k, buf)?;

        for &(label, dir) in &[("Nano", nano_dir), ("Flash", flash_dir)] {
            live.set_phase("verify", &format!("mxfp4-qual {label} block"));
            let spec = crate::engine::nemochonk::spec::NemoChonkSpec::from_dir(dir)
                .map_err(|e| format!("{label} parse NemoChonkSpec: {e}"))?;
            let (blk_idx, moe) = spec
                .blocks
                .iter()
                .find_map(|b| match &b.ffn {
                    Some(crate::engine::nemochonk::spec::FfnSpec::ShortcutMoe(m)) => {
                        Some((b.block_idx, m))
                    }
                    _ => None,
                })
                .ok_or_else(|| format!("{label}: no ShortcutMoe block"))?;
            let e_cnt = spec.moe.num_experts as usize;
            let d_lat = moe.experts.latent_dim as usize;
            let d_exp = moe.experts.expert_hidden_dim as usize;
            let store = SafetensorsStore::open(dir)
                .map_err(|e| format!("{label} open safetensors: {e}"))?;

            // 1. Scan EVERY scale byte across all 512 experts (w1 + w2).
            let mut seen = [false; 256];
            let mut min_s = 255u8;
            let mut max_s = 0u8;
            let mut total_scales = 0u64;
            for e in 0..e_cnt {
                for sname in [
                    moe.experts.w1_scale_name(e as u64),
                    moe.experts.w2_scale_name(e as u64),
                ] {
                    let sbytes = store
                        .tensor_bytes(&sname)
                        .map_err(|err| format!("{label} read '{sname}': {err}"))?
                        .ok_or_else(|| format!("{label} '{sname}' missing bytes"))?;
                    for &s in sbytes {
                        seen[s as usize] = true;
                        min_s = min_s.min(s);
                        max_s = max_s.max(s);
                    }
                    total_scales += sbytes.len() as u64;
                }
            }
            let occurring: Vec<u8> = (0u8..=255).filter(|&s| seen[s as usize]).collect();
            let all_normal = min_s >= 2 && max_s <= 252;
            println!(
                "[{label} block {blk_idx}] scanned {e_cnt} experts ({total_scales} scale bytes): min={min_s} max={max_s} distinct={} all_normal([2..252])={all_normal}",
                occurring.len()
            );
            if !all_normal {
                return Err(format!("{label} block {blk_idx} has out-of-range scales [{min_s}, {max_s}]"));
            }

            // 2. Test ALL 16 codes x ALL occurring scales in this file on real silicon (exact vs host + MME exact vs mme-zero).
            {
                let mut bump = Bump::new(buf);
                let (an, ak, am) = (256usize, 64usize, 4usize);
                let aext = W4Format::MXFP4.tiled_extents(an as u64, ak as u64, 1)?;
                let mut rc = vec![0u8; an * (ak / 2)];
                let mut rs = vec![127u8; an * (ak / 32)];
                for r in 0..an {
                    let sc = occurring[r % occurring.len()];
                    for b in 0..(ak / 32) {
                        rs[r * (ak / 32) + b] = sc;
                    }
                    for cp in 0..(ak / 2) {
                        let lo = ((2 * cp + r) & 15) as u8;
                        let hi = ((2 * cp + 1 + r * 3) & 15) as u8;
                        rc[r * (ak / 2) + cp] = lo | (hi << 4);
                    }
                }
                let mut pc = vec![0u8; aext.code_bytes as usize];
                let mut ps = vec![0u8; aext.scale_bytes as usize];
                pack_mxfp4_expert_into(&rc, &rs, an, ak, NibbleOrder::Interleaved, &mut pc, &mut ps)?;
                let mut rng = Rng::new(777001 + d_exp as u64);
                let mut a_host = vec![0u16; am * ak];
                for v in &mut a_host {
                    *v = f32_to_bf16_rne(rng.f32_sym(0.25));
                }
                let s_pc = bump.alloc(aext.code_bytes)?;
                let s_ps = bump.alloc(aext.scale_bytes)?;
                let s_a = bump.alloc((am * ak * 2) as u64)?;
                let s_b_ex = bump.alloc((an * ak * 2) as u64)?;
                let s_b_mz = bump.alloc((an * ak * 2) as u64)?;
                let s_c_ex = bump.alloc((am * an * 2) as u64)?;
                let s_c_mz = bump.alloc((am * an * 2) as u64)?;
                upload(&mut session, buf, &bump, s_pc, &pc)?;
                upload(&mut session, buf, &bump, s_ps, &ps)?;
                upload(&mut session, buf, &bump, s_a, &u16s_to_bytes(&a_host))?;
                let (s_lo, elo, s_hi, ehi) = split_mxfp4_codes(s_pc, aext)?;
                let mut run_occ = |flag: u32, s_b: Span, s_c: Span| -> Result<(Vec<u16>, Vec<u16>), String> {
                    run_one_dag(&mut session, |b| {
                        let l = k
                            .launch(
                                b,
                                K::Mxfp4Deq.idx(),
                                &[
                                    (s_lo, &[256, (ak / 2) as u32, 1, elo]),
                                    (s_hi, &[256, (ak / 2) as u32, 1, ehi]),
                                    (s_ps, &[256, (ak / 32) as u32, 1, 1]),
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
                            Bf16Matrix::new(s_a.address(), s_a.bytes(), ak as u32),
                            Bf16Matrix::new(s_b.address(), s_b.bytes(), an as u32),
                            Bf16Matrix::new(s_c.address(), s_c.bytes(), an as u32),
                        )
                        .map_err(|e| format!("{e:?}"))?;
                        Ok(vec![
                            Node { op: Operation::Tpc(l), after: vec![] },
                            Node { op: Operation::Gemm(gemm), after: vec![0] },
                        ])
                    })?;
                    Ok((
                        bytes_to_u16s(&download(&mut session, buf, &bump, s_b)?),
                        bytes_to_u16s(&download(&mut session, buf, &bump, s_c)?),
                    ))
                };
                let (b_ex, c_ex) = run_occ(MXFP4_FAST_NORMAL_FLAG, s_b_ex, s_c_ex)?;
                let (_b_mz, c_mz) =
                    run_occ(MXFP4_FAST_NORMAL_FLAG | MXFP4_MME_ZERO_FLAG, s_b_mz, s_c_mz)?;
                let b_want = unpack_tiled_mxfp4_to_kn_bf16(&pc, &ps, aext, 0)?;
                if b_ex != b_want {
                    return Err(format!("{label}: fast-exact mismatch on occurring scales"));
                }
                if c_ex != c_mz {
                    return Err(format!("{label}: mme-zero MME diff on occurring scales"));
                }
                println!(
                    "[PASS] {label} 16 codes x {} occurring scales [{min_s}..{max_s}]: fast-exact=0 diffs vs host, mme-zero MME=0 diffs vs exact",
                    occurring.len()
                );
            }

            // 3. Real block weights across full 512-expert split pool (exercises >2 GiB codes_hi on Flash!):
            //    Upload 10 real experts at indices [0, 1, 2, 127, 255, 256, 384, 509, 510, 511].
            let picked: [i32; 10] = [0, 1, 2, 127, 255, 256, 384, 509, 510, 511];
            let mut rng = Rng::new(991122 + d_exp as u64);
            for &(wname, out_rows, in_cols, is_w1) in &[
                ("w1", d_exp, d_lat, true),
                ("w2", d_lat, d_exp, false),
            ] {
                let ext = W4Format::MXFP4.tiled_extents(out_rows as u64, in_cols as u64, e_cnt as u64)?;
                let mut bump = Bump::new(buf);
                let s_codes = bump.alloc(ext.code_bytes)?;
                let s_scales = bump.alloc(ext.scale_bytes)?;
                let s_who = bump.alloc((picked.len() * 4) as u64)?;
                upload(&mut session, buf, &bump, s_who, &i32s_to_bytes(&picked))?;

                let ec = ext.expert_code_bytes() as usize;
                let es = ext.expert_scale_bytes() as usize;
                let mut one_c = vec![0u8; ec];
                let mut one_s = vec![0u8; es];
                for &e in &picked {
                    let (cn, sn) = if is_w1 {
                        (moe.experts.w1_weight_name(e as u64), moe.experts.w1_scale_name(e as u64))
                    } else {
                        (moe.experts.w2_weight_name(e as u64), moe.experts.w2_scale_name(e as u64))
                    };
                    let cb = store.tensor_bytes(&cn).map_err(|err| format!("{err}"))?.unwrap();
                    let sb = store.tensor_bytes(&sn).map_err(|err| format!("{err}"))?.unwrap();
                    pack_mxfp4_expert_into(
                        cb,
                        sb,
                        out_rows,
                        in_cols,
                        NibbleOrder::Interleaved,
                        &mut one_c,
                        &mut one_s,
                    )?;
                    direct_load::upload(
                        &mut session,
                        buf,
                        bump.offset(s_codes) + (e as u64) * (ec as u64),
                        &one_c,
                    )
                    .map_err(|err| err.to_string())?;
                    direct_load::upload(
                        &mut session,
                        buf,
                        bump.offset(s_scales) + (e as u64) * (es as u64),
                        &one_s,
                    )
                    .map_err(|err| err.to_string())?;
                }

                let (s_lo, elo, s_hi, ehi) = split_mxfp4_codes(s_codes, ext)?;
                let nt = (out_rows / 256) as u32;
                let nblk = (in_cols / 32) as u32;
                let u_cnt = picked.len();
                let s_b_ex = bump.alloc((out_rows * in_cols * u_cnt * 2) as u64)?;
                let s_b_mz = bump.alloc((out_rows * in_cols * u_cnt * 2) as u64)?;

                let mut unpack_all = |flag: u32, s_b: Span| -> Result<(), String> {
                    run_one_dag(&mut session, |b| {
                        let l = k
                            .launch(
                                b,
                                K::Mxfp4DeqSel.idx(),
                                &[
                                    (s_lo, &[256, (in_cols / 2) as u32, nt, elo]),
                                    (s_hi, &[256, (in_cols / 2) as u32, nt, ehi]),
                                    (s_scales, &[256, nblk, nt, e_cnt as u32]),
                                    (s_who, &[u_cnt as u32]),
                                    (s_b, &[out_rows as u32, in_cols as u32, u_cnt as u32, 1]),
                                ],
                                &[flag | 1],
                                space_3d_balanced(nt, u_cnt as u32, nblk)?,
                            )
                            .map_err(|e| e.to_string())?;
                        Ok(vec![Node { op: Operation::Tpc(l), after: vec![] }])
                    })
                };
                unpack_all(MXFP4_FAST_NORMAL_FLAG, s_b_ex)?;
                unpack_all(MXFP4_FAST_NORMAL_FLAG | MXFP4_MME_ZERO_FLAG, s_b_mz)?;

                // Verify expert 0 (lo) and expert 511 (hi, past 2 GiB on Flash) fast-exact vs host bit-exact!
                for (slot, e) in [(0usize, 0i32), (9usize, 511i32)] {
                    let (cn, sn) = if is_w1 {
                        (moe.experts.w1_weight_name(e as u64), moe.experts.w1_scale_name(e as u64))
                    } else {
                        (moe.experts.w2_weight_name(e as u64), moe.experts.w2_scale_name(e as u64))
                    };
                    let cb = store.tensor_bytes(&cn).map_err(|err| format!("{err}"))?.unwrap();
                    let sb = store.tensor_bytes(&sn).map_err(|err| format!("{err}"))?.unwrap();
                    pack_mxfp4_expert_into(cb, sb, out_rows, in_cols, NibbleOrder::Interleaved, &mut one_c, &mut one_s)?;
                    let ext1 = W4Format::MXFP4.tiled_extents(out_rows as u64, in_cols as u64, 1)?;
                    let want = unpack_tiled_mxfp4_to_kn_bf16(&one_c, &one_s, ext1, 0)?;
                    let sl = s_b_ex
                        .subspan((slot * out_rows * in_cols * 2) as u64, (out_rows * in_cols * 2) as u64)
                        .map_err(|err| format!("{err}"))?;
                    let got = bytes_to_u16s(&download(&mut session, buf, &bump, sl)?);
                    if got != want {
                        return Err(format!("{label} {wname} e={e} fast-exact unpacked != host reference"));
                    }
                }

                // Run real MME BF16 GEMM for T=1 and T=4 across all 10 unpacked experts: 0 diffs between exact and mme-zero!
                for t in [1usize, 4usize] {
                    let mut x_host = vec![0u16; t * in_cols];
                    for v in &mut x_host {
                        *v = f32_to_bf16_rne(rng.f32_sym(0.5));
                    }
                    let s_x = bump.alloc((t * in_cols * 2) as u64)?;
                    let s_y_ex = bump.alloc((u_cnt * t * out_rows * 2) as u64)?;
                    let s_y_mz = bump.alloc((u_cnt * t * out_rows * 2) as u64)?;
                    upload(&mut session, buf, &bump, s_x, &u16s_to_bytes(&x_host))?;
                    let mut run_mme = |s_b: Span, s_y: Span| -> Result<Vec<u16>, String> {
                        run_one_dag(&mut session, |_| {
                            let mut nodes = Vec::with_capacity(u_cnt);
                            for slot in 0..u_cnt {
                                let sb = s_b
                                    .subspan((slot * out_rows * in_cols * 2) as u64, (out_rows * in_cols * 2) as u64)
                                    .map_err(|err| format!("{err}"))?;
                                let sy = s_y
                                    .subspan((slot * t * out_rows * 2) as u64, (t * out_rows * 2) as u64)
                                    .map_err(|err| format!("{err}"))?;
                                let g = Gemm::bf16(
                                    t as u32,
                                    in_cols as u32,
                                    out_rows as u32,
                                    Bf16Matrix::new(s_x.address(), s_x.bytes(), in_cols as u32),
                                    Bf16Matrix::new(sb.address(), sb.bytes(), out_rows as u32),
                                    Bf16Matrix::new(sy.address(), sy.bytes(), out_rows as u32),
                                )
                                .map_err(|e| format!("{e:?}"))?;
                                nodes.push(Node { op: Operation::Gemm(g), after: vec![] });
                            }
                            Ok(nodes)
                        })?;
                        Ok(bytes_to_u16s(&download(&mut session, buf, &bump, s_y)?))
                    };
                    let y_ex = run_mme(s_b_ex, s_y_ex)?;
                    let y_mz = run_mme(s_b_mz, s_y_mz)?;
                    if y_ex != y_mz {
                        let diffs = y_ex.iter().zip(&y_mz).filter(|(a, b)| a != b).count();
                        return Err(format!(
                            "{label} block {blk_idx} {wname} T={t}: {diffs} differing bits between exact and mme-zero MME outputs!"
                        ));
                    }
                }
                println!(
                    "[PASS] {label} block {blk_idx} {wname} [{out_rows}x{in_cols}] (pool {:.2} GiB, e=0..511 split lo={elo}/hi={ehi}): fast-exact=0 diffs vs host, mme-zero MME (T=1 & T=4, 10 experts)=0 diffs",
                    ext.code_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                );
            }
        }
        Ok(())
    })();

    let close_res = session.close().map_err(|e| format!("session close: {e}"));
    res?;
    close_res?;
    println!("\n[STEP 1 MXFP4 REAL-SILICON QUALIFICATION COMPLETE: NANO + FLASH 100% PASS]");
    Ok(())
}

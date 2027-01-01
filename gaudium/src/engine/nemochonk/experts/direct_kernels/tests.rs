//! Tests of the launch contracts of the expert kernels.

use super::*;

#[test]
fn space_3d_balanced_uses_all_24_cores_on_nano_and_flash_w1_w2() {
    // Nano w1 (16, 1, 24), Nano w2 (3, 1, 128), Nano w2 W=2 (3, 2, 128),
    // Flash w1 P=2 W=2 (14, 2, 48), Flash w2 P=2 W=2 (3, 2, 224), Flash w1 P=7 W=7 (4, 7, 48).
    for &(n0, n1, n2) in &[
        (16u32, 1u32, 24u32),
        (3, 1, 128),
        (3, 2, 128),
        (3, 3, 128),
        (14, 2, 48),
        (3, 2, 224),
        (4, 7, 48),
        (2, 3, 2),
    ] {
        let sp = space_3d_balanced(n0, n1, n2).expect("valid 3D space");
        assert_eq!(sp.grid, [n0, n1, n2, 1, 1]);
        let cores = worker_count(sp).expect("1..=24 cores");
        let total = u64::from(n0) * u64::from(n1) * u64::from(n2);
        if total >= 24 && (total % 24 == 0) {
            assert_eq!(cores, 24, "expected exact 24-core balance for ({n0},{n1},{n2}), got {sp:?}");
        } else {
            assert!((1..=24).contains(&cores));
        }
    }
    assert!(space_3d_balanced(0, 1, 1).is_err());
}

#[test]
fn mxfp4_deq_mme_zero_flag_requires_fast_normal_flag() {
    use g2cf_exec::arena::Arena;
    let mut arena = Arena::hbm(0x1001_6008_0000_0000, 64 << 20).unwrap();
    let s_lo = arena.persistent(256 * 16 * 2, CACHE_LINE).unwrap();
    let s_hi = arena.persistent(256 * 16 * 2, CACHE_LINE).unwrap();
    let s_sc = arena.persistent(256 * 2 * 2, CACHE_LINE).unwrap();
    let s_out = arena.persistent(512 * 32 * 2, CACHE_LINE).unwrap();
    let t = [
        Tensor::dense(s_lo, &[256, 16, 2, 1]).unwrap(),
        Tensor::dense(s_hi, &[256, 16, 2, 1]).unwrap(),
        Tensor::dense(s_sc, &[256, 1, 2, 2]).unwrap(),
        Tensor::dense(s_out, &[512, 32, 1, 1]).unwrap(),
    ];
    let sp = space_3d_balanced(2, 1, 1).unwrap();
    // Generic (0), fast-exact (bit 30), and mme-zero (bit 30|31) are accepted.
    assert!(validate_deq::<3, 1>(&t, &[0, 1], &sp).is_ok());
    assert!(validate_deq::<3, 1>(&t, &[0, MXFP4_FAST_NORMAL_FLAG | 1], &sp).is_ok());
    assert!(validate_deq::<3, 1>(&t, &[0, MXFP4_FAST_NORMAL_FLAG | MXFP4_MME_ZERO_FLAG | 1], &sp).is_ok());
    // Bit 31 without bit 30 is rejected at bind time.
    assert!(validate_deq::<3, 1>(&t, &[0, MXFP4_MME_ZERO_FLAG | 1], &sp).is_err());
}

#[test]
fn nc_fp8_quant_and_descale_contracts_accept_valid_shapes_and_reject_invalid() {
    use crate::engine::direct_abi::host_table;
    use g2cf_exec::{arena::Arena, tpc::KERNEL_BYTES};

    assert_eq!(DEFS.len(), K::V2PlanPlaceR.idx() + 1);
    assert_eq!(K::NcBf16ToFp8Row.file(), "nc_bf16_to_fp8_row_gaudi2.o");
    assert_eq!(K::NcFp8DescaleBf16.file(), "nc_fp8_descale_bf16_gaudi2.o");
    assert_eq!(K::V2RoutePlanR.file(), "v2_route_plan_r_gaudi2.o");
    assert_eq!(K::V2PlanPlaceR.file(), "v2_plan_place_r_gaudi2.o");

    let auth = host_table(&DEFS, None).expect("host_table(DEFS)");
    let code_base = Arena::hbm(0x1001_60f8_0000_0000, auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();

    for &rows in &[1u32, 4, 16, 64, 1024] {
        for &width in &[128u32, 384, 512, 2048, 4096, 6144, 8192, 16384] {
            let mut arena = Arena::hbm(0x1001_6008_0000_0000, 256 << 20).unwrap();
            let s_bf = arena.persistent(u64::from(width) * u64::from(rows) * 2, CACHE_LINE).unwrap();
            let s_f8 = arena.persistent(u64::from(width) * u64::from(rows), CACHE_LINE).unwrap();
            let s_rs = arena.persistent(64 * u64::from(rows) * 4, CACHE_LINE).unwrap();
            let s_ws = arena.persistent(u64::from(width) * 2, CACHE_LINE).unwrap();
            let s_out = arena.persistent(u64::from(width) * u64::from(rows) * 2, CACHE_LINE).unwrap();
            let bufs = [arena.backing(), code_base];
            let launcher = HostLauncher { buffers: &bufs, code_base, auth: &auth };

            // Valid quant launch across Flash/Nano widths and odd multiples of 128.
            launcher
                .launch(
                    K::NcBf16ToFp8Row,
                    &[(s_bf, &[width, rows]), (s_f8, &[width, rows]), (s_rs, &[64, rows])],
                    &[],
                    space_1d(rows).unwrap(),
                )
                .unwrap_or_else(|e| panic!("quant rows={rows} K={width}: {e}"));

            // Valid descale launch across 2D {N/128, rows} grids.
            launcher
                .launch(
                    K::NcFp8DescaleBf16,
                    &[
                        (s_bf, &[width, rows]),
                        (s_ws, &[width]),
                        (s_rs, &[64, rows]),
                        (s_out, &[width, rows]),
                    ],
                    &[],
                    space_2d(width / 128, rows).unwrap(),
                )
                .unwrap_or_else(|e| panic!("descale rows={rows} N={width}: {e}"));
        }
    }

    // Negative checks: non-128 width, aliasing output, wrong scale width, extra scalar, wrong grid.
    let mut arena = Arena::hbm(0x1001_6008_0000_0000, 16 << 20).unwrap();
    let s_bf = arena.persistent(512 * 4 * 2, CACHE_LINE).unwrap();
    let s_f8 = arena.persistent(512 * 4, CACHE_LINE).unwrap();
    let s_rs = arena.persistent(64 * 4 * 4, CACHE_LINE).unwrap();
    let s_ws = arena.persistent(512 * 2, CACHE_LINE).unwrap();
    let s_out = arena.persistent(512 * 4 * 2, CACHE_LINE).unwrap();
    let s_bad_w = arena.persistent(192 * 4 * 2, CACHE_LINE).unwrap();
    let s_bad_f8 = arena.persistent(192 * 4, CACHE_LINE).unwrap();
    let s_bad_rs = arena.persistent(32 * 4 * 4, CACHE_LINE).unwrap();
    let bufs = [arena.backing(), code_base];
    let launcher = HostLauncher { buffers: &bufs, code_base, auth: &auth };

    // Quant rejects: K % 128 != 0, row_scale dim0 != 64, aliasing out/in, extra scalar, wrong grid.
    assert!(launcher
        .launch(
            K::NcBf16ToFp8Row,
            &[(s_bad_w, &[192, 4]), (s_bad_f8, &[192, 4]), (s_rs, &[64, 4])],
            &[],
            space_1d(4).unwrap(),
        )
        .is_err());
    assert!(launcher
        .launch(
            K::NcBf16ToFp8Row,
            &[(s_bf, &[512, 4]), (s_f8, &[512, 4]), (s_bad_rs, &[32, 4])],
            &[],
            space_1d(4).unwrap(),
        )
        .is_err());
    assert!(launcher
        .launch(
            K::NcBf16ToFp8Row,
            &[(s_bf, &[512, 4]), (s_f8, &[512, 4]), (s_rs, &[64, 4])],
            &[0],
            space_1d(4).unwrap(),
        )
        .is_err());
    assert!(launcher
        .launch(
            K::NcBf16ToFp8Row,
            &[(s_bf, &[512, 4]), (s_f8, &[512, 4]), (s_rs, &[64, 4])],
            &[],
            space_1d(2).unwrap(),
        )
        .is_err());

    // Descale rejects: aliasing out == raw, weight_scale mismatch, row_scale != 64, wrong grid.
    assert!(launcher
        .launch(
            K::NcFp8DescaleBf16,
            &[(s_bf, &[512, 4]), (s_ws, &[512]), (s_rs, &[64, 4]), (s_bf, &[512, 4])],
            &[],
            space_2d(4, 4).unwrap(),
        )
        .is_err());
    assert!(launcher
        .launch(
            K::NcFp8DescaleBf16,
            &[(s_bf, &[512, 4]), (s_ws, &[256]), (s_rs, &[64, 4]), (s_out, &[512, 4])],
            &[],
            space_2d(4, 4).unwrap(),
        )
        .is_err());
    assert!(launcher
        .launch(
            K::NcFp8DescaleBf16,
            &[(s_bf, &[512, 4]), (s_ws, &[512]), (s_bad_rs, &[32, 4]), (s_out, &[512, 4])],
            &[],
            space_2d(4, 4).unwrap(),
        )
        .is_err());
    assert!(launcher
        .launch(
            K::NcFp8DescaleBf16,
            &[(s_bf, &[512, 4]), (s_ws, &[512]), (s_rs, &[64, 4]), (s_out, &[512, 4])],
            &[],
            space_2d(2, 4).unwrap(),
        )
        .is_err());
}

#[test]
fn indexed_unpack_slot_padding_is_sram_only_and_does_not_enlarge_the_grid() {
    use g2cf_exec::arena::{Arena, SRAM_BYTES};
    let mut arena = Arena::hbm(0x1001_6008_0000_0000, 1 << 20).unwrap();
    let mut view = |bytes, dims: &[u32]| Tensor::dense(arena.persistent(bytes, CACHE_LINE).unwrap(), dims).unwrap();
    let sram = Arena::sram(SRAM_BYTES).unwrap().backing();
    let slot = |pitch| Tensor::dense(sram.subspan(0, 2048 * u64::from(pitch)).unwrap(), &[512, pitch, 2, 1]).unwrap();
    let mut t = [
        view(8192, &[256, 16, 2, 1]), view(8192, &[256, 16, 2, 1]), view(1024, &[256, 1, 2, 2]),
        view(8, &[2]), slot(64),
    ];
    let grid = space_3d_balanced(2, 2, 1).unwrap();
    let piece = [1 | (1 << 16)];
    validate_deq::<4, 0>(&t, &piece, &grid).unwrap();
    assert!(validate_deq::<4, 0>(&t, &piece, &space_3d_balanced(2, 2, 2).unwrap()).is_err());
    t[4] = slot(16);
    assert!(validate_deq::<4, 0>(&t, &piece, &grid).is_err());
    t[4] = view(2048 * 64, &[512, 64, 2, 1]);
    assert!(validate_deq::<4, 0>(&t, &piece, &grid).is_err());
}

/// Exact host model of `v2_split_2row`'s row assignment (`kernels/tpc/v2_act_ops_gaudi2.c`,
/// `-DOP_SPLIT`), using checked 32-bit unsigned arithmetic to prove zero intermediate overflow
/// across the full validated launch contract (`h_shift <= 6`, `1 <= g_stride <= 65,535`).
fn replay_v2_split_2row_workers(
    h_shift: u32,
    g_stride: u32,
    slot_used: &[u32],
    space: IndexSpace,
) -> Vec<u32> {
    const MAX_SPLIT_SLOTS: u32 = 2048;
    let h = 1u32 << h_shift;
    let h_mask = h - 1;
    let n_slots = slot_used.len() as u32;
    let m_out = n_slots.checked_mul(h).expect("m_out overflow");
    let n_blk = (m_out - 1) / g_stride + 1;
    let n_slots_used = m_out >> h_shift;
    let mut visits = vec![0u32; m_out as usize];

    let boxes0 = space.grid[0].div_ceil(space.box_size[0]);
    let boxes1 = space.grid[1].div_ceil(space.box_size[1]);
    for b1 in 0..boxes1 {
        let off1 = b1 * space.box_size[1];
        let sz1 = (space.grid[1] - off1).min(space.box_size[1]);
        for b0 in 0..boxes0 {
            let off0 = b0 * space.box_size[0];
            let sz0 = (space.grid[0] - off0).min(space.box_size[0]);
            if sz0 == 0 || sz1 == 0 {
                continue;
            }
            let mut my_begin = 0u32;
            let mut my_end = None;
            if h_shift >= 5
                && off1 == 0
                && n_slots_used > 0
                && n_slots_used <= MAX_SPLIT_SLOTS
                && (n_slots_used << h_shift) == m_out
                && n_slots_used <= n_slots
                && sz1 >= n_blk
            {
                let mut total_active = 0u32;
                let mut clamped = Vec::with_capacity(n_slots_used as usize);
                for &raw in &slot_used[..n_slots_used as usize] {
                    let u = (raw & 0x7F).min(h);
                    clamped.push(u);
                    total_active = total_active.checked_add(u).expect("total_active overflow");
                }
                if total_active == 0 {
                    continue;
                }
                let lane_lo = off0;
                let lane_hi = off0.checked_add(sz0).expect("lane_hi overflow").min(g_stride);
                if lane_lo >= lane_hi {
                    continue;
                }
                let u_q = total_active / g_stride;
                let u_r = total_active - u_q.checked_mul(g_stride).expect("q*g overflow");
                let b_lo = u_q
                    .checked_mul(lane_lo)
                    .and_then(|v| v.checked_add(u_r.checked_mul(lane_lo)? / g_stride))
                    .expect("my_begin u32 overflow");
                let b_hi = u_q
                    .checked_mul(lane_hi)
                    .and_then(|v| v.checked_add(u_r.checked_mul(lane_hi)? / g_stride))
                    .expect("my_end u32 overflow");
                // Verify exact equality with 64-bit floor(A * c / G).
                assert_eq!(
                    u64::from(b_lo),
                    u64::from(total_active) * u64::from(lane_lo) / u64::from(g_stride)
                );
                assert_eq!(
                    u64::from(b_hi),
                    u64::from(total_active) * u64::from(lane_hi) / u64::from(g_stride)
                );
                if b_lo >= b_hi {
                    continue;
                }
                my_begin = b_lo;
                my_end = Some((b_hi, clamped));
            }

            if let Some((end_idx, clamped)) = my_end {
                let mut prefix = 0u32;
                for (s_loc, &u) in clamped.iter().enumerate() {
                    if prefix >= end_idx {
                        break;
                    }
                    let from = my_begin.saturating_sub(prefix);
                    let to = end_idx.saturating_sub(prefix).min(u);
                    prefix += u;
                    for j in from..to {
                        let m = ((s_loc as u32) << h_shift) + j;
                        visits[m as usize] += 1;
                    }
                }
            } else {
                for blk in off1..(off1 + sz1) {
                    for lane in off0..(off0 + sz0) {
                        let cand_m = lane + g_stride * blk;
                        if cand_m >= m_out {
                            continue;
                        }
                        let s = cand_m >> h_shift;
                        let j = cand_m & h_mask;
                        let used = slot_used[s as usize] & 0x7F;
                        if j < used {
                            visits[cand_m as usize] += 1;
                        }
                    }
                }
            }
        }
    }
    visits
}

#[test]
fn v2_split_2row_contract_and_partition_cover_every_active_row_including_issue_1461() {
    use g2cf_exec::arena::Arena;

    let check_case = |label: &str, k: u32, h_shift: u32, g_stride: u32, box_size: [u32; 5], slot_used: &[u32]| {
        let h = 1u32 << h_shift;
        let n_slots = slot_used.len() as u32;
        let m_out = n_slots * h;
        let n_blk = m_out.div_ceil(g_stride);
        let space = IndexSpace {
            base: [0; 5],
            grid: [g_stride, n_blk, 1, 1, 1],
            box_size,
            first_tpc: 0,
        };
        let z_bytes = u64::from(k) * 2;
        let rm_bytes = u64::from(m_out) * 4;
        let sm_bytes = 4 * u64::from(n_slots) * 4;
        let a_bytes = u64::from(k) * u64::from(2 * m_out);
        let sx_bytes = 64 * u64::from(m_out) * 4;
        let total = z_bytes + rm_bytes + sm_bytes + a_bytes + sx_bytes + 4096;
        let mut arena = Arena::hbm(0x1001_6008_0000_0000, total).unwrap();
        let t = [
            Tensor::dense(arena.persistent(z_bytes, CACHE_LINE).unwrap(), &[k, 1]).unwrap(),
            Tensor::dense(arena.persistent(rm_bytes, CACHE_LINE).unwrap(), &[m_out]).unwrap(),
            Tensor::dense(arena.persistent(sm_bytes, CACHE_LINE).unwrap(), &[4, n_slots]).unwrap(),
            Tensor::dense(arena.persistent(a_bytes, CACHE_LINE).unwrap(), &[k, 2 * m_out]).unwrap(),
            Tensor::dense(arena.persistent(sx_bytes, CACHE_LINE).unwrap(), &[64, m_out]).unwrap(),
        ];
        let pack_hg = h_shift | (g_stride << 8);
        validate_v2_split_2row(&t, &[pack_hg], &space)
            .unwrap_or_else(|e| panic!("{label}: validator rejected valid launch: {e:?}"));

        let visits = replay_v2_split_2row_workers(h_shift, g_stride, slot_used, space);
        for (s, &raw) in slot_used.iter().enumerate() {
            let used = (raw & 0x7F).min(h);
            for j in 0..h {
                let m = (s as u32 * h + j) as usize;
                let expect = u32::from(j < used);
                assert_eq!(
                    visits[m], expect,
                    "{label}: row m={m} (slot={s}, j={j}, used={used}) visited {} times, expected {expect}",
                    visits[m]
                );
            }
        }
    };

    // 1. Exact Issue #1461 reproducer: K=256, H=64, 2,048 full slots (131,072 active rows),
    //    g_stride=32,768, grid=box=[32768, 4, 1, 1, 1].
    let full_2048 = vec![64u32; 2048];
    check_case("issue-1461-repro", 256, 6, 32_768, [32_768, 4, 1, 1, 1], &full_2048);
    // Multi-worker dim-0 tiling of the same grid (24 cores).
    check_case("issue-1461-24cores", 256, 6, 32_768, [1_366, 4, 1, 1, 1], &full_2048);

    // 2. Absolute largest allowed 16-bit g_stride=65,535 with full 2,048 slots (131,072 active)
    //    and worst-case remainder r=65,534 (131,069 active => r * lane_hi = 4,294,770,690 < u32::MAX).
    check_case("max-g-stride-single", 256, 6, 65_535, [65_535, 3, 1, 1, 1], &full_2048);
    check_case("max-g-stride-24cores", 256, 6, 65_535, [2_731, 3, 1, 1, 1], &full_2048);
    check_case("max-g-stride-dim1-fallback", 256, 6, 65_535, [65_535, 1, 1, 1, 1], &full_2048);
    let mut worst_rem = vec![64u32; 2048];
    worst_rem[2047] = 61; // 2047*64 + 61 = 131,069 = 1*65535 + 65534
    check_case("max-g-stride-worst-rem-single", 256, 6, 65_535, [65_535, 3, 1, 1, 1], &worst_rem);
    check_case("max-g-stride-worst-rem-24cores", 256, 6, 65_535, [2_731, 3, 1, 1, 1], &worst_rem);

    // 3. Ordinary served interleaved-24 paths across T=1..4096 (including wider verify/inline
    //    MTP T=9..16 direct path at H=16, H=32 balancing boundary at T=17, 4K wide tiles with
    //    n_slots=1,266, all-zero active rows, and >2,048 slots direct fallback).
    for &(label, h_shift, n_slots) in &[
        ("served-t1-h1", 0u32, 6u32),
        ("served-t4-h4", 2, 24),
        ("served-t8-h8", 3, 48),
        ("served-t9-t16-h16-direct", 4, 96),
        ("served-t17-h32-boundary", 5, 102),
        ("served-t1024-h32", 5, 704),
        ("served-t4096-h32", 5, 1_266),
        ("served-max-2048-h64", 6, 2_048),
        ("fallback-2049-slots-h32", 5, 2_049),
    ] {
        let h = 1u32 << h_shift;
        let used: Vec<u32> = (0..n_slots).map(|s| (s * 7 + 3) % (h + 1)).collect();
        let (g, sp) = space_interleaved_24(n_slots * h).unwrap();
        check_case(label, 1024, h_shift, g, sp.box_size, &used);
    }
    let zeros_96 = vec![0u32; 96];
    let (g0, sp0) = space_interleaved_24(96 * 32).unwrap();
    check_case("served-empty-active", 1024, 5, g0, sp0.box_size, &zeros_96);
}

#[test]
fn v2_route_plan_r_and_plan_place_r_contracts_enforce_route_word_bounds() {
    use crate::engine::direct_abi::host_table;
    use g2cf_exec::{arena::Arena, tpc::KERNEL_BYTES};

    let auth = host_table(&DEFS, None).expect("host_table(DEFS)");
    let code_base = Arena::hbm(0x1001_60f8_0000_0000, auth.len() as u64 * KERNEL_BYTES)
        .unwrap()
        .backing();
    let mut arena = Arena::hbm(0x1001_6008_0000_0000, 64 << 20).unwrap();

    // 1-pass V2RoutePlanR at T=16, K=10, E=512, H=16 (h_shift=4), d_lat=1536, w_exp=3, n_slots=162.
    let (k, rows1, e, h_shift1, d_lat, w_exp, n_slots1) = (10u32, 16u32, 512u32, 4u32, 1536u32, 3u32, 162u32);
    let m_tot1 = n_slots1 * (1 << h_shift1);
    let (c_waves1, w1_cols, w2_cols) = (54u32, 6u32, 2u32);
    let n_words1 = n_slots1 * (w1_cols + w2_cols);
    let pack_hd1 = h_shift1 | (d_lat << 16);
    let pack_wc1 = w_exp | (c_waves1 << 8) | (w1_cols << 20) | (w2_cols << 26);

    let s_ids1 = arena.persistent(u64::from(k * rows1) * 4, CACHE_LINE).unwrap();
    let s_rwin1 = arena.persistent(u64::from(k * rows1) * 4, CACHE_LINE).unwrap();
    let s_em = arena.persistent(u64::from(4 * e) * 4, CACHE_LINE).unwrap();
    let s_rm1 = arena.persistent(u64::from(m_tot1) * 4, CACHE_LINE).unwrap();
    let s_sm1 = arena.persistent(u64::from(4 * k * rows1) * 4, CACHE_LINE).unwrap();
    let s_rws1 = arena.persistent(u64::from(k * rows1) * 4, CACHE_LINE).unwrap();
    let s_slm1 = arena.persistent(u64::from(4 * n_slots1) * 4, CACHE_LINE).unwrap();
    let s_rt1 = arena.persistent(u64::from(n_words1) * 4, CACHE_LINE).unwrap();
    let s_rt1_short = arena.persistent(u64::from(n_words1 - 1) * 4, CACHE_LINE).unwrap();

    // 3-pass V2PlanPlaceR at T=1024, K=10, E=512, G=24, H=32 (h_shift=5), w_exp=3, n_slots=816, c_waves=54.
    let (rows3, g, h_shift3, n_slots3, c_waves3) = (1024u32, 24u32, 5u32, 816u32, 54u32);
    let m_tot3 = n_slots3 * (1 << h_shift3);
    let n_words3 = n_slots3 * (w1_cols + w2_cols);
    let pack_hd3 = h_shift3 | (d_lat << 16);
    let pack_ts3 = rows3.div_ceil(g) | (n_slots3.div_ceil(g) << 16);
    let pack_wc3 = w_exp | (c_waves3 << 8) | (w1_cols << 20) | (w2_cols << 26);

    let s_ids3 = arena.persistent(u64::from(k * rows3) * 4, CACHE_LINE).unwrap();
    let s_bef3 = arena.persistent(u64::from(e * (g + 1)) * 4, CACHE_LINE).unwrap();
    let s_rm3 = arena.persistent(u64::from(m_tot3) * 4, CACHE_LINE).unwrap();
    let s_sm3 = arena.persistent(u64::from(4 * k * rows3) * 4, CACHE_LINE).unwrap();
    let s_slm3 = arena.persistent(u64::from(4 * n_slots3) * 4, CACHE_LINE).unwrap();
    let s_rt3 = arena.persistent(u64::from(n_words3) * 4, CACHE_LINE).unwrap();

    let bufs = [arena.backing(), code_base];
    let launcher = HostLauncher { buffers: &bufs, code_base, auth: &auth };

    launcher
        .launch(
            K::V2RoutePlanR,
            &[
                (s_ids1, &[k, rows1]),
                (s_rwin1, &[k, rows1]),
                (s_em, &[4, e]),
                (s_rm1, &[m_tot1]),
                (s_sm1, &[4, k, rows1]),
                (s_rws1, &[k, rows1]),
                (s_slm1, &[4, n_slots1]),
                (s_rt1, &[n_words1]),
            ],
            &[pack_hd1, n_slots1, pack_wc1],
            space_1d(1).unwrap(),
        )
        .expect("valid V2RoutePlanR launch");

    // Reject short route_words buffer, w_exp > 6, or c_waves > n_waves.
    assert!(launcher
        .launch(
            K::V2RoutePlanR,
            &[
                (s_ids1, &[k, rows1]),
                (s_rwin1, &[k, rows1]),
                (s_em, &[4, e]),
                (s_rm1, &[m_tot1]),
                (s_sm1, &[4, k, rows1]),
                (s_rws1, &[k, rows1]),
                (s_slm1, &[4, n_slots1]),
                (s_rt1_short, &[n_words1 - 1]),
            ],
            &[pack_hd1, n_slots1, pack_wc1],
            space_1d(1).unwrap(),
        )
        .is_err());
    for bad_wc in [
        7 | (c_waves1 << 8) | (w1_cols << 20) | (w2_cols << 26),
        w_exp | ((c_waves1 + 1) << 8) | (w1_cols << 20) | (w2_cols << 26),
        w_exp | (c_waves1 << 8) | (w2_cols << 26),
    ] {
        assert!(launcher
            .launch(
                K::V2RoutePlanR,
                &[
                    (s_ids1, &[k, rows1]),
                    (s_rwin1, &[k, rows1]),
                    (s_em, &[4, e]),
                    (s_rm1, &[m_tot1]),
                    (s_sm1, &[4, k, rows1]),
                    (s_rws1, &[k, rows1]),
                    (s_slm1, &[4, n_slots1]),
                    (s_rt1, &[n_words1]),
                ],
                &[pack_hd1, n_slots1, bad_wc],
                space_1d(1).unwrap(),
            )
            .is_err());
    }

    launcher
        .launch(
            K::V2PlanPlaceR,
            &[
                (s_ids3, &[k, rows3]),
                (s_em, &[4, e]),
                (s_bef3, &[e, g + 1]),
                (s_rm3, &[m_tot3]),
                (s_sm3, &[4, k, rows3]),
                (s_slm3, &[4, n_slots3]),
                (s_rt3, &[n_words3]),
            ],
            &[pack_hd3, n_slots3, pack_ts3, pack_wc3],
            space_1d(g).unwrap(),
        )
        .expect("valid V2PlanPlaceR launch");
}

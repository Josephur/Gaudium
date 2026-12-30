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

    assert_eq!(DEFS.len(), K::NcFp8DescaleBf16.idx() + 1);
    assert_eq!(K::NcBf16ToFp8Row.file(), "nc_bf16_to_fp8_row_gaudi2.o");
    assert_eq!(K::NcFp8DescaleBf16.file(), "nc_fp8_descale_bf16_gaudi2.o");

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

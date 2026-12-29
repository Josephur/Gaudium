//! 6x16 host-vision GEMM/attention microkernels (AVX2+FMA and portable scalar).
//!
//! Ordinary Cargo builds use the existing Rust `std::arch::x86_64` AVX2+FMA intrinsics.
//! Native OpenRattle Linux x86-64 builds call the matching System V assembly leaves in
//! `microkernel_x86_64.S` only when the caller passes `use_avx2 = true` from the shared
//! CPU+OS feature check (`vision::cpu::has_avx2_fma`).

/// Register tile dimensions for the AVX2+FMA / scalar microkernel.
pub(crate) const MR: usize = 6;
pub(crate) const NR: usize = 16;

/// Packs `mr <= MR` rows of `a[M, K]` starting at `(m0, k0)` for `kc` columns into `MR`-strided
/// `k`-major panel `dst[kc * MR]`.
#[inline]
pub(crate) fn pack_a_panel(
    a: &[f32],
    k_stride: usize,
    m0: usize,
    mr: usize,
    k0: usize,
    kc: usize,
    dst: &mut [f32],
) {
    assert!(mr <= MR, "pack_a_panel mr ({mr}) exceeds MR ({MR})");
    if kc == 0 {
        return;
    }
    // TODO(rusty-bends-overhaul): `pack_a_panel` reads strictly `mr` rows in `m0..m0+mr` and
    // `kc` columns in `k0..k0+kc` from `a`, and writes strictly `kc * MR` f32s to `dst`.
    let dst_need = kc
        .checked_mul(MR)
        .expect("pack_a_panel dst length overflow");
    assert!(
        dst.len() >= dst_need,
        "pack_a_panel dst too short: {} < {dst_need}",
        dst.len()
    );
    let k_end = k0.checked_add(kc).expect("pack_a_panel k range overflow");
    assert!(
        k_end <= k_stride,
        "pack_a_panel k range {k0}..{k_end} exceeds k_stride {k_stride}"
    );
    let m_end = m0.checked_add(mr).expect("pack_a_panel m range overflow");
    let a_need = m_end
        .checked_mul(k_stride)
        .expect("pack_a_panel a length overflow");
    assert!(
        a.len() >= a_need,
        "pack_a_panel a too short: {} < {a_need}",
        a.len()
    );

    if mr == MR {
        for k in 0..kc {
            let kk = k0 + k;
            let o = k * MR;
            // SAFETY: bounds for `dst[..kc * MR]` and `a[..(m0 + MR) * k_stride]` with
            // `k0 + kc <= k_stride` were checked above.
            unsafe {
                let ap = a.as_ptr();
                *dst.get_unchecked_mut(o) = *ap.add(m0 * k_stride + kk);
                *dst.get_unchecked_mut(o + 1) = *ap.add((m0 + 1) * k_stride + kk);
                *dst.get_unchecked_mut(o + 2) = *ap.add((m0 + 2) * k_stride + kk);
                *dst.get_unchecked_mut(o + 3) = *ap.add((m0 + 3) * k_stride + kk);
                *dst.get_unchecked_mut(o + 4) = *ap.add((m0 + 4) * k_stride + kk);
                *dst.get_unchecked_mut(o + 5) = *ap.add((m0 + 5) * k_stride + kk);
            }
        }
    } else {
        for k in 0..kc {
            let kk = k0 + k;
            let o = k * MR;
            for i in 0..mr {
                dst[o + i] = a[(m0 + i) * k_stride + kk];
            }
            for i in mr..MR {
                dst[o + i] = 0.0;
            }
        }
    }
}

/// 6x16 BF16 microkernel dispatch: `c[6, 16] += a_pack[kc, 6] @ bf16_to_f32(b_pack_bf16[kc, 16])`.
///
/// # Safety
/// When `use_avx2` is true, the caller must have verified CPU and OS support for AVX2 and FMA.
#[inline]
pub(crate) unsafe fn microkernel_6x16_bf16(
    use_avx2: bool,
    kc: usize,
    a_pack: &[f32],
    b_pack_bf16: &[u16],
    c: &mut [f32; MR * NR],
) {
    // TODO(rusty-bends-overhaul): BF16 6x16 microkernel runs AVX2+FMA only with verified CPU+OS
    // support and reads strictly `kc * MR` f32s from `a_pack` and `kc * NR` u16s from `b_pack_bf16`.
    let a_need = kc
        .checked_mul(MR)
        .expect("host vision BF16 microkernel a_pack length overflow");
    let b_need = kc
        .checked_mul(NR)
        .expect("host vision BF16 microkernel b_pack length overflow");
    assert!(
        a_pack.len() >= a_need,
        "host vision BF16 microkernel a_pack too short: {} < {a_need}",
        a_pack.len()
    );
    assert!(
        b_pack_bf16.len() >= b_need,
        "host vision BF16 microkernel b_pack too short: {} < {b_need}",
        b_pack_bf16.len()
    );

    #[cfg(all(target_arch = "x86_64", not(feature = "openrattle-native")))]
    if use_avx2 {
        microkernel_6x16_bf16_avx2(kc, a_pack.as_ptr(), b_pack_bf16.as_ptr(), c);
        return;
    }

    #[cfg(all(
        feature = "openrattle-native",
        target_os = "linux",
        target_arch = "x86_64"
    ))]
    if use_avx2 {
        gaudium_host_vit_microkernel_6x16_bf16_avx2_fma(
            kc,
            a_pack.as_ptr(),
            b_pack_bf16.as_ptr(),
            c.as_mut_ptr(),
        );
        return;
    }

    #[cfg(not(any(
        all(target_arch = "x86_64", not(feature = "openrattle-native")),
        all(
            feature = "openrattle-native",
            target_os = "linux",
            target_arch = "x86_64"
        )
    )))]
    let _ = use_avx2;

    microkernel_6x16_bf16_scalar(kc, a_pack, b_pack_bf16, c);
}

/// 6x16 F32 microkernel dispatch: `c[6, 16] += a_pack[kc, 6] @ b_pack[kc, 16]`.
///
/// # Safety
/// When `use_avx2` is true, the caller must have verified CPU and OS support for AVX2 and FMA.
#[inline]
pub(crate) unsafe fn microkernel_6x16_f32(
    use_avx2: bool,
    kc: usize,
    a_pack: &[f32],
    b_pack: &[f32],
    c: &mut [f32; MR * NR],
) {
    // TODO(rusty-bends-overhaul): F32 6x16 microkernel runs AVX2+FMA only with verified CPU+OS
    // support and reads strictly `kc * MR` f32s from `a_pack` and `kc * NR` f32s from `b_pack`.
    let a_need = kc
        .checked_mul(MR)
        .expect("host vision F32 microkernel a_pack length overflow");
    let b_need = kc
        .checked_mul(NR)
        .expect("host vision F32 microkernel b_pack length overflow");
    assert!(
        a_pack.len() >= a_need,
        "host vision F32 microkernel a_pack too short: {} < {a_need}",
        a_pack.len()
    );
    assert!(
        b_pack.len() >= b_need,
        "host vision F32 microkernel b_pack too short: {} < {b_need}",
        b_pack.len()
    );

    #[cfg(all(target_arch = "x86_64", not(feature = "openrattle-native")))]
    if use_avx2 {
        microkernel_6x16_f32_avx2(kc, a_pack.as_ptr(), b_pack.as_ptr(), c);
        return;
    }

    #[cfg(all(
        feature = "openrattle-native",
        target_os = "linux",
        target_arch = "x86_64"
    ))]
    if use_avx2 {
        gaudium_host_vit_microkernel_6x16_f32_avx2_fma(
            kc,
            a_pack.as_ptr(),
            b_pack.as_ptr(),
            c.as_mut_ptr(),
        );
        return;
    }

    #[cfg(not(any(
        all(target_arch = "x86_64", not(feature = "openrattle-native")),
        all(
            feature = "openrattle-native",
            target_os = "linux",
            target_arch = "x86_64"
        )
    )))]
    let _ = use_avx2;

    microkernel_6x16_f32_scalar(kc, a_pack, b_pack, c);
}

/// 6x16 AVX2+FMA microkernel: `c[6, 16] += a_pack[kc, 6] @ bf16_to_f32(b_pack[kc, 16])`.
#[cfg(all(target_arch = "x86_64", not(feature = "openrattle-native")))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn microkernel_6x16_bf16_avx2(
    kc: usize,
    a_pack: *const f32,
    b_pack_bf16: *const u16,
    c: &mut [f32; MR * NR],
) {
    use std::arch::x86_64::*;

    let cp = c.as_mut_ptr();
    let mut c00 = _mm256_loadu_ps(cp);
    let mut c01 = _mm256_loadu_ps(cp.add(8));
    let mut c10 = _mm256_loadu_ps(cp.add(16));
    let mut c11 = _mm256_loadu_ps(cp.add(24));
    let mut c20 = _mm256_loadu_ps(cp.add(32));
    let mut c21 = _mm256_loadu_ps(cp.add(40));
    let mut c30 = _mm256_loadu_ps(cp.add(48));
    let mut c31 = _mm256_loadu_ps(cp.add(56));
    let mut c40 = _mm256_loadu_ps(cp.add(64));
    let mut c41 = _mm256_loadu_ps(cp.add(72));
    let mut c50 = _mm256_loadu_ps(cp.add(80));
    let mut c51 = _mm256_loadu_ps(cp.add(88));

    let mut ap = a_pack;
    let mut bp = b_pack_bf16;
    for _ in 0..kc {
        let w0 = _mm_loadu_si128(bp as *const __m128i);
        let w1 = _mm_loadu_si128(bp.add(8) as *const __m128i);
        let b0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w0), 16));
        let b1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(w1), 16));

        let a0 = _mm256_broadcast_ss(&*ap);
        c00 = _mm256_fmadd_ps(a0, b0, c00);
        c01 = _mm256_fmadd_ps(a0, b1, c01);

        let a1 = _mm256_broadcast_ss(&*ap.add(1));
        c10 = _mm256_fmadd_ps(a1, b0, c10);
        c11 = _mm256_fmadd_ps(a1, b1, c11);

        let a2 = _mm256_broadcast_ss(&*ap.add(2));
        c20 = _mm256_fmadd_ps(a2, b0, c20);
        c21 = _mm256_fmadd_ps(a2, b1, c21);

        let a3 = _mm256_broadcast_ss(&*ap.add(3));
        c30 = _mm256_fmadd_ps(a3, b0, c30);
        c31 = _mm256_fmadd_ps(a3, b1, c31);

        let a4 = _mm256_broadcast_ss(&*ap.add(4));
        c40 = _mm256_fmadd_ps(a4, b0, c40);
        c41 = _mm256_fmadd_ps(a4, b1, c41);

        let a5 = _mm256_broadcast_ss(&*ap.add(5));
        c50 = _mm256_fmadd_ps(a5, b0, c50);
        c51 = _mm256_fmadd_ps(a5, b1, c51);

        ap = ap.add(MR);
        bp = bp.add(NR);
    }

    _mm256_storeu_ps(cp, c00);
    _mm256_storeu_ps(cp.add(8), c01);
    _mm256_storeu_ps(cp.add(16), c10);
    _mm256_storeu_ps(cp.add(24), c11);
    _mm256_storeu_ps(cp.add(32), c20);
    _mm256_storeu_ps(cp.add(40), c21);
    _mm256_storeu_ps(cp.add(48), c30);
    _mm256_storeu_ps(cp.add(56), c31);
    _mm256_storeu_ps(cp.add(64), c40);
    _mm256_storeu_ps(cp.add(72), c41);
    _mm256_storeu_ps(cp.add(80), c50);
    _mm256_storeu_ps(cp.add(88), c51);
}

/// Portable scalar 6x16 BF16 microkernel fallback.
pub(crate) fn microkernel_6x16_bf16_scalar(
    kc: usize,
    a_pack: &[f32],
    b_pack_bf16: &[u16],
    c: &mut [f32; MR * NR],
) {
    for k in 0..kc {
        let ar = &a_pack[k * MR..(k + 1) * MR];
        let br = &b_pack_bf16[k * NR..(k + 1) * NR];
        let mut bf = [0.0f32; NR];
        for j in 0..NR {
            bf[j] = f32::from_bits(u32::from(br[j]) << 16);
        }
        for i in 0..MR {
            let ai = ar[i];
            let cr = &mut c[i * NR..(i + 1) * NR];
            for j in 0..NR {
                cr[j] += ai * bf[j];
            }
        }
    }
}

/// 6x16 AVX2+FMA microkernel for F32 operands: `c[6, 16] += a_pack[kc, 6] @ b_pack[kc, 16]`.
#[cfg(all(target_arch = "x86_64", not(feature = "openrattle-native")))]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn microkernel_6x16_f32_avx2(
    kc: usize,
    a_pack: *const f32,
    b_pack: *const f32,
    c: &mut [f32; MR * NR],
) {
    use std::arch::x86_64::*;

    let cp = c.as_mut_ptr();
    let mut c00 = _mm256_loadu_ps(cp);
    let mut c01 = _mm256_loadu_ps(cp.add(8));
    let mut c10 = _mm256_loadu_ps(cp.add(16));
    let mut c11 = _mm256_loadu_ps(cp.add(24));
    let mut c20 = _mm256_loadu_ps(cp.add(32));
    let mut c21 = _mm256_loadu_ps(cp.add(40));
    let mut c30 = _mm256_loadu_ps(cp.add(48));
    let mut c31 = _mm256_loadu_ps(cp.add(56));
    let mut c40 = _mm256_loadu_ps(cp.add(64));
    let mut c41 = _mm256_loadu_ps(cp.add(72));
    let mut c50 = _mm256_loadu_ps(cp.add(80));
    let mut c51 = _mm256_loadu_ps(cp.add(88));

    let mut ap = a_pack;
    let mut bp = b_pack;
    for _ in 0..kc {
        let b0 = _mm256_loadu_ps(bp);
        let b1 = _mm256_loadu_ps(bp.add(8));

        let a0 = _mm256_broadcast_ss(&*ap);
        c00 = _mm256_fmadd_ps(a0, b0, c00);
        c01 = _mm256_fmadd_ps(a0, b1, c01);

        let a1 = _mm256_broadcast_ss(&*ap.add(1));
        c10 = _mm256_fmadd_ps(a1, b0, c10);
        c11 = _mm256_fmadd_ps(a1, b1, c11);

        let a2 = _mm256_broadcast_ss(&*ap.add(2));
        c20 = _mm256_fmadd_ps(a2, b0, c20);
        c21 = _mm256_fmadd_ps(a2, b1, c21);

        let a3 = _mm256_broadcast_ss(&*ap.add(3));
        c30 = _mm256_fmadd_ps(a3, b0, c30);
        c31 = _mm256_fmadd_ps(a3, b1, c31);

        let a4 = _mm256_broadcast_ss(&*ap.add(4));
        c40 = _mm256_fmadd_ps(a4, b0, c40);
        c41 = _mm256_fmadd_ps(a4, b1, c41);

        let a5 = _mm256_broadcast_ss(&*ap.add(5));
        c50 = _mm256_fmadd_ps(a5, b0, c50);
        c51 = _mm256_fmadd_ps(a5, b1, c51);

        ap = ap.add(MR);
        bp = bp.add(NR);
    }

    _mm256_storeu_ps(cp, c00);
    _mm256_storeu_ps(cp.add(8), c01);
    _mm256_storeu_ps(cp.add(16), c10);
    _mm256_storeu_ps(cp.add(24), c11);
    _mm256_storeu_ps(cp.add(32), c20);
    _mm256_storeu_ps(cp.add(40), c21);
    _mm256_storeu_ps(cp.add(48), c30);
    _mm256_storeu_ps(cp.add(56), c31);
    _mm256_storeu_ps(cp.add(64), c40);
    _mm256_storeu_ps(cp.add(72), c41);
    _mm256_storeu_ps(cp.add(80), c50);
    _mm256_storeu_ps(cp.add(88), c51);
}

/// Portable scalar 6x16 F32 microkernel fallback.
pub(crate) fn microkernel_6x16_f32_scalar(
    kc: usize,
    a_pack: &[f32],
    b_pack: &[f32],
    c: &mut [f32; MR * NR],
) {
    for k in 0..kc {
        let ar = &a_pack[k * MR..(k + 1) * MR];
        let br = &b_pack[k * NR..(k + 1) * NR];
        for i in 0..MR {
            let ai = ar[i];
            let cr = &mut c[i * NR..(i + 1) * NR];
            for j in 0..NR {
                cr[j] += ai * br[j];
            }
        }
    }
}

#[cfg(all(
    feature = "openrattle-native",
    target_os = "linux",
    target_arch = "x86_64"
))]
unsafe extern "C" {
    fn gaudium_host_vit_microkernel_6x16_bf16_avx2_fma(
        kc: usize,
        a_pack: *const f32,
        b_pack_bf16: *const u16,
        c: *mut f32,
    );
    fn gaudium_host_vit_microkernel_6x16_f32_avx2_fma(
        kc: usize,
        a_pack: *const f32,
        b_pack: *const f32,
        c: *mut f32,
    );
}

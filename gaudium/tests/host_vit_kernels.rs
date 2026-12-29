//! CPU-only contract for the host-vision 6x16 BF16 and F32 microkernels in both frontends.
//!
//! Exercises the exact production module (`gaudium/src/vision/host_vit/microkernel.rs`) under both
//! ordinary Cargo (Rust AVX2+FMA intrinsics) and native OpenRattle (`microkernel_x86_64.S` +
//! `vision/cpu.rs` / `vision/cpu_x86_64.S`), checking:
//! - bit-for-bit FMA order and rounding against IEEE-754 `fmaf`,
//! - distinct FMA vs masked-scalar dispatch on cancellation vectors,
//! - bit-for-bit masked scalar fallback parity against `microkernel_6x16_*_scalar`,
//! - `pack_a_panel` and `MR`/`NR`/`KC` tails plus unaligned offsets, and
//! - Linux `mmap`/`mprotect(PROT_NONE)` guarded load/store bounds including `kc == 0`.

#[path = "../src/vision/cpu.rs"]
mod cpu;
#[path = "../src/vision/host_vit/microkernel.rs"]
mod microkernel;

use microkernel::{
    microkernel_6x16_bf16, microkernel_6x16_bf16_scalar, microkernel_6x16_f32,
    microkernel_6x16_f32_scalar, pack_a_panel, MR, NR,
};

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn f32_to_bf16_rne(f: f32) -> u16 {
    let u = f.to_bits();
    if (u & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((u >> 16) | 0x0040) as u16;
    }
    let rounded = u.wrapping_add(0x7FFF + ((u >> 16) & 1));
    (rounded >> 16) as u16
}

fn det_f32(seed: u64, len: usize, scale: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
        out.push((u * 2.0 - 1.0) * scale);
    }
    out
}

fn det_bf16(seed: u64, len: usize, scale: f32) -> Vec<u16> {
    det_f32(seed, len, scale)
        .into_iter()
        .map(f32_to_bf16_rne)
        .collect()
}

fn fnv1a_f32_bits(state: &mut u64, vals: &[f32]) {
    for &v in vals {
        for b in v.to_bits().to_le_bytes() {
            *state ^= u64::from(b);
            *state = state.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

fn assert_bits_eq(got: &[f32], want: &[f32], label: &str) {
    assert_eq!(got.len(), want.len(), "{label}: length mismatch");
    for (idx, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
        assert_eq!(
            g.to_bits(),
            w.to_bits(),
            "{label}[{idx}]: got {g} (0x{:08x}), want {w} (0x{:08x})",
            g.to_bits(),
            w.to_bits()
        );
    }
}

#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn fmaf(a: f32, b: f32, c: f32) -> f32;
}

#[inline]
fn exact_fma(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(target_os = "linux")]
    // SAFETY: `fmaf` is a pure C99 libm math function with no pointer arguments.
    unsafe {
        fmaf(a, b, c)
    }
    #[cfg(not(target_os = "linux"))]
    {
        a.mul_add(b, c)
    }
}

fn ref_6x16_bf16_fma(kc: usize, a_pack: &[f32], b_pack_bf16: &[u16], c: &mut [f32; MR * NR]) {
    for k in 0..kc {
        let ar = &a_pack[k * MR..(k + 1) * MR];
        let br = &b_pack_bf16[k * NR..(k + 1) * NR];
        for i in 0..MR {
            let ai = ar[i];
            let cr = &mut c[i * NR..(i + 1) * NR];
            for j in 0..NR {
                cr[j] = exact_fma(ai, bf16_to_f32(br[j]), cr[j]);
            }
        }
    }
}

fn ref_6x16_f32_fma(kc: usize, a_pack: &[f32], b_pack: &[f32], c: &mut [f32; MR * NR]) {
    for k in 0..kc {
        let ar = &a_pack[k * MR..(k + 1) * MR];
        let br = &b_pack[k * NR..(k + 1) * NR];
        for i in 0..MR {
            let ai = ar[i];
            let cr = &mut c[i * NR..(i + 1) * NR];
            for j in 0..NR {
                cr[j] = exact_fma(ai, br[j], cr[j]);
            }
        }
    }
}

fn check_fma_vs_scalar_distinction(use_avx2: bool) {
    // BF16 cancellation: a = 1 + 2^-23, b = 1 + 2^-7 (exact in BF16), c = -(1 + 2^-7 + 2^-23).
    // Two-rounding mul+add drops 2^-30 and yields 0.0; single-rounding FMA yields +2^-30 (0x3080_0000).
    let a_bf16 = [f32::from_bits(0x3f80_0001); MR];
    let b_bf16 = [0x3f81u16; NR];
    let c_bf16_init = [f32::from_bits(0xbf81_0001); MR * NR];

    let mut c_scalar = c_bf16_init;
    // SAFETY: `use_avx2 = false` selects the portable scalar path.
    unsafe {
        microkernel_6x16_bf16(false, 1, &a_bf16, &b_bf16, &mut c_scalar);
    }
    assert_bits_eq(&c_scalar, &[0.0f32; MR * NR], "bf16 masked scalar cancellation");

    if use_avx2 {
        let mut c_fma = c_bf16_init;
        // SAFETY: `use_avx2` was verified by `has_avx2_fma()`.
        unsafe {
            microkernel_6x16_bf16(true, 1, &a_bf16, &b_bf16, &mut c_fma);
        }
        let want_fma = [f32::from_bits(0x3080_0000); MR * NR];
        assert_bits_eq(&c_fma, &want_fma, "bf16 avx2+fma cancellation");
    }

    // F32 cancellation: a = 1 + 2^-23, b = 1 - 2^-23, c = -1.0.
    // Two-rounding mul+add yields 0.0; single-rounding FMA yields -2^-46 (0xa880_0000).
    let a_f32 = [f32::from_bits(0x3f80_0001); MR];
    let b_f32 = [f32::from_bits(0x3f7f_fffe); NR];
    let c_f32_init = [-1.0f32; MR * NR];

    let mut c_scalar = c_f32_init;
    // SAFETY: `use_avx2 = false` selects the portable scalar path.
    unsafe {
        microkernel_6x16_f32(false, 1, &a_f32, &b_f32, &mut c_scalar);
    }
    assert_bits_eq(&c_scalar, &[0.0f32; MR * NR], "f32 masked scalar cancellation");

    if use_avx2 {
        let mut c_fma = c_f32_init;
        // SAFETY: `use_avx2` was verified by `has_avx2_fma()`.
        unsafe {
            microkernel_6x16_f32(true, 1, &a_f32, &b_f32, &mut c_fma);
        }
        let want_fma = [f32::from_bits(0xa880_0000); MR * NR];
        assert_bits_eq(&c_fma, &want_fma, "f32 avx2+fma cancellation");
    }
}

fn check_microkernel_fixtures(use_avx2: bool) -> (u64, u64) {
    let mut scalar_hash = 0xcbf2_9ce4_8422_2325u64;
    let mut fma_hash = 0xcbf2_9ce4_8422_2325u64;

    let kcs = [0usize, 1, 2, 3, 5, 7, 8, 15, 16, 17, 19, 64, 72, 255, 256, 257];
    let a_offsets = [0usize, 1, 2, 3];
    let b_offsets = [0usize, 1, 2, 3, 7];

    for (idx, &kc) in kcs.iter().enumerate() {
        let a_off = a_offsets[idx % a_offsets.len()];
        let b_off = b_offsets[idx % b_offsets.len()];

        let a_buf = det_f32(100 + idx as u64, a_off + kc * MR + 3, 1.75);
        let b_bf16_buf = det_bf16(200 + idx as u64, b_off + kc * NR + 5, 1.25);
        let b_f32_buf = det_f32(300 + idx as u64, b_off + kc * NR + 5, 1.25);
        let c_init_vec = det_f32(400 + idx as u64, MR * NR, 0.5);
        let mut c_init = [0.0f32; MR * NR];
        c_init.copy_from_slice(&c_init_vec);
        // Inject distinct special finite edge values across rows and columns.
        if idx % 2 == 0 {
            c_init[0] = -0.0;
            c_init[15] = f32::from_bits(0x0000_0001); // smallest positive subnormal
            c_init[47] = -f32::from_bits(0x0000_0001);
            c_init[95] = 1e-20;
        }

        let a_slice = &a_buf[a_off..a_off + kc * MR];
        let b_bf16_slice = &b_bf16_buf[b_off..b_off + kc * NR];
        let b_f32_slice = &b_f32_buf[b_off..b_off + kc * NR];

        // BF16 masked scalar vs direct scalar
        let mut c_got_scalar = c_init;
        let mut c_want_scalar = c_init;
        // SAFETY: `use_avx2 = false` runs the scalar fallback.
        unsafe {
            microkernel_6x16_bf16(false, kc, a_slice, b_bf16_slice, &mut c_got_scalar);
        }
        microkernel_6x16_bf16_scalar(kc, a_slice, b_bf16_slice, &mut c_want_scalar);
        assert_bits_eq(&c_got_scalar, &c_want_scalar, "bf16 masked scalar");
        fnv1a_f32_bits(&mut scalar_hash, &c_got_scalar);

        // F32 masked scalar vs direct scalar
        let mut c_got_scalar = c_init;
        let mut c_want_scalar = c_init;
        // SAFETY: `use_avx2 = false` runs the scalar fallback.
        unsafe {
            microkernel_6x16_f32(false, kc, a_slice, b_f32_slice, &mut c_got_scalar);
        }
        microkernel_6x16_f32_scalar(kc, a_slice, b_f32_slice, &mut c_want_scalar);
        assert_bits_eq(&c_got_scalar, &c_want_scalar, "f32 masked scalar");
        fnv1a_f32_bits(&mut scalar_hash, &c_got_scalar);

        if use_avx2 {
            // BF16 AVX2+FMA vs exact IEEE-754 FMA reference
            let mut c_got_fma = c_init;
            let mut c_want_fma = c_init;
            // SAFETY: `use_avx2` was verified by `has_avx2_fma()`.
            unsafe {
                microkernel_6x16_bf16(true, kc, a_slice, b_bf16_slice, &mut c_got_fma);
            }
            ref_6x16_bf16_fma(kc, a_slice, b_bf16_slice, &mut c_want_fma);
            assert_bits_eq(&c_got_fma, &c_want_fma, "bf16 avx2+fma");
            fnv1a_f32_bits(&mut fma_hash, &c_got_fma);

            // F32 AVX2+FMA vs exact IEEE-754 FMA reference
            let mut c_got_fma = c_init;
            let mut c_want_fma = c_init;
            // SAFETY: `use_avx2` was verified by `has_avx2_fma()`.
            unsafe {
                microkernel_6x16_f32(true, kc, a_slice, b_f32_slice, &mut c_got_fma);
            }
            ref_6x16_f32_fma(kc, a_slice, b_f32_slice, &mut c_want_fma);
            assert_bits_eq(&c_got_fma, &c_want_fma, "f32 avx2+fma");
            fnv1a_f32_bits(&mut fma_hash, &c_got_fma);
        }
    }

    (scalar_hash, fma_hash)
}

fn check_pack_and_tails(use_avx2: bool) {
    // Exercise `pack_a_panel` for every `mr in 1..=6`, `nr` column tails `1..=16`,
    // and split-KC accumulation (`300 = 256 + 44` must be bit-for-bit identical to single `300`).
    let k_total = 300usize;
    let a_full = det_f32(701, 13 * k_total, 0.9);
    let b_bf16_full = det_bf16(702, k_total * NR, 0.7);
    let b_f32_full = det_f32(703, k_total * NR, 0.7);

    for mr in 1..=MR {
        for m0 in [0usize, 3, 7] {
            let mut a_pack_whole = vec![f32::NAN; k_total * MR];
            pack_a_panel(&a_full, k_total, m0, mr, 0, k_total, &mut a_pack_whole);
            // Zero-padded tail rows must be exact 0.0.
            for k in 0..k_total {
                for i in 0..mr {
                    assert_eq!(
                        a_pack_whole[k * MR + i].to_bits(),
                        a_full[(m0 + i) * k_total + k].to_bits()
                    );
                }
                for i in mr..MR {
                    assert_eq!(a_pack_whole[k * MR + i].to_bits(), 0.0f32.to_bits());
                }
            }

            // Pack two KC chunks (256 + 44) and compare against the single-shot pack.
            let mut a_pack_c0 = vec![0.0f32; 256 * MR];
            let mut a_pack_c1 = vec![0.0f32; 44 * MR];
            pack_a_panel(&a_full, k_total, m0, mr, 0, 256, &mut a_pack_c0);
            pack_a_panel(&a_full, k_total, m0, mr, 256, 44, &mut a_pack_c1);

            for nr in [1usize, 7, 8, 9, 15, 16] {
                // Zero-pad columns `nr..NR` just like `PackedLinear` / `k_pack` / `v_pack`.
                let mut b_bf16 = b_bf16_full.clone();
                let mut b_f32 = b_f32_full.clone();
                for k in 0..k_total {
                    for j in nr..NR {
                        b_bf16[k * NR + j] = 0;
                        b_f32[k * NR + j] = 0.0;
                    }
                }

                let init_vals = det_f32(800 + (mr * 31 + nr) as u64, MR * NR, 0.25);
                let mut c_init = [0.0f32; MR * NR];
                for i in 0..mr {
                    for j in 0..nr {
                        c_init[i * NR + j] = init_vals[i * NR + j];
                    }
                }

                for mode_avx2 in if use_avx2 { [false, true] } else { [false, false] } {
                    // BF16: single KC=300 vs split 256 + 44
                    let mut c_whole = c_init;
                    let mut c_split = c_init;
                    // SAFETY: `mode_avx2` is true only when `use_avx2` was verified.
                    unsafe {
                        microkernel_6x16_bf16(
                            mode_avx2,
                            k_total,
                            &a_pack_whole,
                            &b_bf16,
                            &mut c_whole,
                        );
                        microkernel_6x16_bf16(
                            mode_avx2,
                            256,
                            &a_pack_c0,
                            &b_bf16[..256 * NR],
                            &mut c_split,
                        );
                        microkernel_6x16_bf16(
                            mode_avx2,
                            44,
                            &a_pack_c1,
                            &b_bf16[256 * NR..],
                            &mut c_split,
                        );
                    }
                    assert_bits_eq(&c_split, &c_whole, "bf16 split kc tail");
                    for i in mr..MR {
                        for j in 0..NR {
                            assert_eq!(c_whole[i * NR + j].to_bits(), 0.0f32.to_bits());
                        }
                    }
                    for i in 0..MR {
                        for j in nr..NR {
                            assert_eq!(c_whole[i * NR + j].to_bits(), 0.0f32.to_bits());
                        }
                    }

                    // F32: single KC=300 vs split 256 + 44
                    let mut c_whole = c_init;
                    let mut c_split = c_init;
                    // SAFETY: `mode_avx2` is true only when `use_avx2` was verified.
                    unsafe {
                        microkernel_6x16_f32(
                            mode_avx2,
                            k_total,
                            &a_pack_whole,
                            &b_f32,
                            &mut c_whole,
                        );
                        microkernel_6x16_f32(
                            mode_avx2,
                            256,
                            &a_pack_c0,
                            &b_f32[..256 * NR],
                            &mut c_split,
                        );
                        microkernel_6x16_f32(
                            mode_avx2,
                            44,
                            &a_pack_c1,
                            &b_f32[256 * NR..],
                            &mut c_split,
                        );
                    }
                    assert_bits_eq(&c_split, &c_whole, "f32 split kc tail");
                    for i in mr..MR {
                        for j in 0..NR {
                            assert_eq!(c_whole[i * NR + j].to_bits(), 0.0f32.to_bits());
                        }
                    }
                    for i in 0..MR {
                        for j in nr..NR {
                            assert_eq!(c_whole[i * NR + j].to_bits(), 0.0f32.to_bits());
                        }
                    }
                }
            }
        }
    }
}

#[cfg(target_os = "linux")]
mod guarded_bounds {
    use super::*;
    use std::ffi::c_void;

    const PROT_NONE: i32 = 0x0;
    const PROT_READ: i32 = 0x1;
    const PROT_WRITE: i32 = 0x2;
    const MAP_PRIVATE: i32 = 0x02;
    const MAP_ANONYMOUS: i32 = 0x20;
    const MAP_FAILED: *mut c_void = usize::MAX as *mut c_void;
    const PAGE: usize = 4096;

    unsafe extern "C" {
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            off: i64,
        ) -> *mut c_void;
        fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
    }

    struct GuardedSlab {
        base: *mut u8,
        data_bytes: usize,
        total_bytes: usize,
    }

    impl GuardedSlab {
        fn new(data_pages: usize) -> Self {
            let data_bytes = data_pages * PAGE;
            let total_bytes = data_bytes + PAGE;
            // SAFETY: anonymous private mapping followed by a trailing PROT_NONE guard page.
            unsafe {
                let ptr = mmap(
                    std::ptr::null_mut(),
                    total_bytes,
                    PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS,
                    -1,
                    0,
                );
                assert_ne!(ptr, MAP_FAILED, "mmap failed");
                let guard = ptr.cast::<u8>().add(data_bytes).cast::<c_void>();
                assert_eq!(mprotect(guard, PAGE, PROT_NONE), 0, "mprotect guard failed");
                Self {
                    base: ptr.cast::<u8>(),
                    data_bytes,
                    total_bytes,
                }
            }
        }

        /// Returns a slice of `len` elements whose final byte lands at the exact end of the
        /// writable region, immediately before the `PROT_NONE` guard page.
        unsafe fn tail_slice_mut<T>(&mut self, len: usize) -> &mut [T] {
            let bytes = len * std::mem::size_of::<T>();
            assert!(bytes <= self.data_bytes);
            let off = self.data_bytes - bytes;
            assert_eq!(off % std::mem::align_of::<T>(), 0);
            std::slice::from_raw_parts_mut(self.base.add(off).cast::<T>(), len)
        }
    }

    impl Drop for GuardedSlab {
        fn drop(&mut self) {
            // SAFETY: `self.base` and `self.total_bytes` came from `mmap`.
            unsafe {
                let _ = munmap(self.base.cast::<c_void>(), self.total_bytes);
            }
        }
    }

    pub fn check(use_avx2: bool) {
        let mut a_slab = GuardedSlab::new(4);
        let mut b_bf16_slab = GuardedSlab::new(4);
        let mut b_f32_slab = GuardedSlab::new(8);
        let mut c_slab = GuardedSlab::new(1);

        // `kc = 0` places the slice pointers directly on the PROT_NONE guard page;
        // any dereference of `a_pack` or `b_pack` will SIGSEGV.
        for &kc in &[0usize, 1, 7, 17, 256] {
            let a_src = det_f32(900 + kc as u64, kc * MR, 1.0);
            let b_bf16_src = det_bf16(950 + kc as u64, kc * NR, 1.0);
            let b_f32_src = det_f32(980 + kc as u64, kc * NR, 1.0);
            let c_init_vec = det_f32(990 + kc as u64, MR * NR, 0.5);
            let mut c_init = [0.0f32; MR * NR];
            c_init.copy_from_slice(&c_init_vec);

            // SAFETY: each slice sits within the writable pages right before the guard page
            // (for `kc = 0`, zero-length slices point at the guard boundary and must not be read).
            unsafe {
                let a_buf = a_slab.tail_slice_mut::<f32>(kc * MR);
                a_buf.copy_from_slice(&a_src);
                let b_bf16_buf = b_bf16_slab.tail_slice_mut::<u16>(kc * NR);
                b_bf16_buf.copy_from_slice(&b_bf16_src);
                let b_f32_buf = b_f32_slab.tail_slice_mut::<f32>(kc * NR);
                b_f32_buf.copy_from_slice(&b_f32_src);

                let c_slice = c_slab.tail_slice_mut::<f32>(MR * NR);
                let c_arr: &mut [f32; MR * NR] = c_slice.try_into().unwrap();

                for mode_avx2 in if use_avx2 { [false, true] } else { [false, false] } {
                    *c_arr = c_init;
                    microkernel_6x16_bf16(mode_avx2, kc, a_buf, b_bf16_buf, c_arr);
                    let mut want = c_init;
                    if mode_avx2 {
                        ref_6x16_bf16_fma(kc, a_buf, b_bf16_buf, &mut want);
                    } else {
                        microkernel_6x16_bf16_scalar(kc, a_buf, b_bf16_buf, &mut want);
                    }
                    assert_bits_eq(c_arr, &want, "guarded bf16");

                    *c_arr = c_init;
                    microkernel_6x16_f32(mode_avx2, kc, a_buf, b_f32_buf, c_arr);
                    let mut want = c_init;
                    if mode_avx2 {
                        ref_6x16_f32_fma(kc, a_buf, b_f32_buf, &mut want);
                    } else {
                        microkernel_6x16_f32_scalar(kc, a_buf, b_f32_buf, &mut want);
                    }
                    assert_bits_eq(c_arr, &want, "guarded f32");
                }
            }
        }

        // Also test unaligned BF16 (2-byte aligned, 2 bytes before the guard page) and
        // unaligned F32 (4-byte aligned, 4 bytes before the guard page).
        let kc = 17usize;
        let a_src = det_f32(1100, kc * MR, 1.0);
        let b_bf16_src = det_bf16(1101, kc * NR, 1.0);
        let b_f32_src = det_f32(1103, kc * NR, 1.0);
        let mut c_init = [0.0f32; MR * NR];
        c_init.copy_from_slice(&det_f32(1102, MR * NR, 0.5));
        unsafe {
            let a_buf = a_slab.tail_slice_mut::<f32>(kc * MR);
            a_buf.copy_from_slice(&a_src);

            let b_bf16_padded = b_bf16_slab.tail_slice_mut::<u16>(kc * NR + 1);
            b_bf16_padded[..kc * NR].copy_from_slice(&b_bf16_src);
            b_bf16_padded[kc * NR] = 0xdead;
            let b_bf16_unaligned = &b_bf16_padded[..kc * NR];
            assert_eq!((b_bf16_unaligned.as_ptr() as usize) % 4, 2);

            let b_f32_padded = b_f32_slab.tail_slice_mut::<f32>(kc * NR + 1);
            b_f32_padded[..kc * NR].copy_from_slice(&b_f32_src);
            b_f32_padded[kc * NR] = f32::NAN;
            let b_f32_unaligned = &b_f32_padded[..kc * NR];
            assert_eq!((b_f32_unaligned.as_ptr() as usize) % 16, 12);

            let c_slice = c_slab.tail_slice_mut::<f32>(MR * NR);
            let c_arr: &mut [f32; MR * NR] = c_slice.try_into().unwrap();
            for mode_avx2 in if use_avx2 { [false, true] } else { [false, false] } {
                *c_arr = c_init;
                microkernel_6x16_bf16(mode_avx2, kc, a_buf, b_bf16_unaligned, c_arr);
                let mut want = c_init;
                if mode_avx2 {
                    ref_6x16_bf16_fma(kc, a_buf, b_bf16_unaligned, &mut want);
                } else {
                    microkernel_6x16_bf16_scalar(kc, a_buf, b_bf16_unaligned, &mut want);
                }
                assert_bits_eq(c_arr, &want, "guarded unaligned bf16");

                *c_arr = c_init;
                microkernel_6x16_f32(mode_avx2, kc, a_buf, b_f32_unaligned, c_arr);
                let mut want = c_init;
                if mode_avx2 {
                    ref_6x16_f32_fma(kc, a_buf, b_f32_unaligned, &mut want);
                } else {
                    microkernel_6x16_f32_scalar(kc, a_buf, b_f32_unaligned, &mut want);
                }
                assert_bits_eq(c_arr, &want, "guarded unaligned f32");
            }
        }
    }
}

#[cfg_attr(test, test)]
fn host_vit_kernels() {
    const EXPECTED_SCALAR_FNV1A: u64 = 0x0b1e_5961_1a5c_3225;
    const EXPECTED_FMA_FNV1A: u64 = 0xcdcc_69e7_f8d8_388f;

    let use_avx2 = cpu::has_avx2_fma();
    if use_avx2 {
        assert!(cpu::has_avx2(), "has_avx2_fma() implies has_avx2()");
    }
    check_fma_vs_scalar_distinction(use_avx2);
    let (scalar_hash, fma_hash) = check_microkernel_fixtures(use_avx2);
    assert_eq!(
        scalar_hash, EXPECTED_SCALAR_FNV1A,
        "scalar fallback digest mismatch"
    );
    if use_avx2 {
        assert_eq!(
            fma_hash, EXPECTED_FMA_FNV1A,
            "avx2+fma digest mismatch"
        );
    }
    check_pack_and_tails(use_avx2);
    #[cfg(target_os = "linux")]
    guarded_bounds::check(use_avx2);

    // Report digests so cross-frontend runs can confirm identical bits directly.
    #[cfg(not(test))]
    println!(
        "host ViT 6x16 kernels passed (avx2_fma={use_avx2}, scalar_fnv1a=0x{scalar_hash:016x}, fma_fnv1a=0x{fma_hash:016x})"
    );
}

#[cfg(not(test))]
fn main() {
    host_vit_kernels();
}

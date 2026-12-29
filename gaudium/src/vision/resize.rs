//! Antialiased bicubic resampling of RGB8, as the reference image processors do it: uint8 in and
//! out, int16 fixed-point weights, the horizontal pass first, each pass rounded and clamped.
//!
//! The plain passes are the definition. On x86-64 with AVX2 (`vision::cpu::has_avx2`) the same sums
//! of whole numbers are computed several at a time: by intrinsics in a Cargo build, by the assembly
//! leaves of `resize_x86_64.S` in a native OpenRattle build for Linux.

fn aa_cubic(x: f64) -> f64 {
    let a = -0.5f64;
    let x = x.abs();
    if x < 1.0 {
        ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        ((a * x - 5.0 * a) * x + 8.0 * a) * x - 4.0 * a
    } else {
        0.0
    }
}

/// Fixed-point resampling taps of one axis: per output position a window `[lo, lo + n)` of the
/// input and `ksize` int16 weights at `precision` fractional bits.
pub(super) struct AxisWeights {
    pub(super) lo: Vec<usize>,
    pub(super) n: Vec<usize>,
    pub(super) w: Vec<i16>,
    pub(super) ksize: usize,
    pub(super) precision: u32,
}

pub(super) fn make_weights(input: usize, output: usize) -> AxisWeights {
    let scale = input as f64 / output as f64;
    let support = if scale >= 1.0 { 2.0 * scale } else { 2.0 };
    let invscale = if scale >= 1.0 { 1.0 / scale } else { 1.0 };
    let ksize = (support.ceil() as usize) * 2 + 1;
    let mut lo = vec![0usize; output];
    let mut n = vec![0usize; output];
    let mut wd = vec![0.0f64; output * ksize];
    let mut wmax = 0.0f64;
    for i in 0..output {
        let center = scale * (i as f64 + 0.5);
        let xmin = ((center - support + 0.5) as i64).max(0);
        let xsize = (((center + support + 0.5) as i64).min(input as i64) - xmin)
            .clamp(0, ksize as i64) as usize;
        let row = &mut wd[i * ksize..(i + 1) * ksize];
        let mut total = 0.0f64;
        for (j, slot) in row.iter_mut().enumerate().take(xsize) {
            let v = aa_cubic(((j as i64 + xmin) as f64 - center + 0.5) * invscale);
            *slot = v;
            total += v;
        }
        if total != 0.0 {
            for slot in row.iter_mut().take(xsize) {
                *slot /= total;
                wmax = wmax.max(*slot);
            }
        }
        lo[i] = xmin as usize;
        n[i] = xsize;
    }
    // the largest precision that keeps every weight below 2^15
    let mut precision = 0u32;
    while precision < 22 {
        let next = (0.5 + wmax * f64::from(1u32 << (precision + 1))) as i32;
        if next >= (1 << 15) {
            break;
        }
        precision += 1;
    }
    let unit = f64::from(1u32 << precision);
    let w = wd
        .iter()
        .map(|&v| {
            let v = v * unit;
            (if v < 0.0 {
                (v - 0.5).trunc()
            } else {
                (v + 0.5).trunc()
            }) as i16
        })
        .collect();
    AxisWeights {
        lo,
        n,
        w,
        ksize,
        precision,
    }
}

#[inline]
fn clip8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// Antialiased bicubic resize of RGB8 (`a = -0.5`, the kernel support widened by the downscale
/// factor). A dimension whose size does not change is not resampled.
pub fn resize_rgb(src: &[u8], w: usize, h: usize, ow: usize, oh: usize) -> Vec<u8> {
    let across = (ow != w).then(|| resize_across(src, w, h, &make_weights(w, ow)));
    if oh == h {
        return across.unwrap_or_else(|| src.to_vec());
    }
    resize_down(across.as_deref().unwrap_or(src), 3 * ow, h, &make_weights(h, oh))
}

/// Resamples every row of `h` rows of `w` pixels.
pub(super) fn resize_across(src: &[u8], w: usize, h: usize, ax: &AxisWeights) -> Vec<u8> {
    assert_eq!(src.len(), w * h * 3);
    let mut out = vec![0u8; h * ax.lo.len() * 3];
    if out.is_empty() {
        return out;
    }
    #[cfg(all(target_arch = "x86_64", any(not(feature = "openrattle-native"), target_os = "linux")))]
    if super::cpu::has_avx2() {
        use wide::Quads;
        let quads = Quads::of(ax, w);
        // (the last rows are read from a copy with room behind it)
        let mut end = vec![0u8; w * 3 + Quads::BEHIND];
        for (y, out) in out.chunks_exact_mut(ax.lo.len() * 3).enumerate() {
            let row = src.get(y * w * 3..(y + 1) * w * 3 + Quads::BEHIND).unwrap_or_else(|| {
                end[..w * 3].copy_from_slice(&src[y * w * 3..(y + 1) * w * 3]);
                &end
            });
            // SAFETY: the processor has AVX2.
            unsafe { quads.row(row, out) };
        }
        return out;
    }
    for (row, out) in src.chunks_exact(w * 3).zip(out.chunks_exact_mut(ax.lo.len() * 3)) {
        row_across(row, ax, out);
    }
    out
}

pub(super) fn row_across(row: &[u8], ax: &AxisWeights, out: &mut [u8]) {
    for (x, px) in out.chunks_exact_mut(3).enumerate() {
        let k = &ax.w[x * ax.ksize..][..ax.n[x]];
        for (c, v) in px.iter_mut().enumerate() {
            let from = row[ax.lo[x] * 3 + c..].iter().step_by(3);
            let sum: i32 = from.zip(k).map(|(&p, &k)| i32::from(p) * i32::from(k)).sum();
            *v = clip8((sum + (1 << (ax.precision - 1))) >> ax.precision);
        }
    }
}

/// Resamples every column of `h` rows of `len` bytes.
pub(super) fn resize_down(src: &[u8], len: usize, h: usize, ax: &AxisWeights) -> Vec<u8> {
    assert_eq!(src.len(), len * h);
    let mut out = vec![0u8; ax.lo.len() * len];
    if len == 0 {
        return out;
    }
    for (y, out) in out.chunks_exact_mut(len).enumerate() {
        let k = &ax.w[y * ax.ksize..][..ax.n[y]];
        let rows = &src[ax.lo[y] * len..][..k.len() * len];
        #[cfg(all(target_arch = "x86_64", any(not(feature = "openrattle-native"), target_os = "linux")))]
        if super::cpu::has_avx2() {
            // SAFETY: the processor has AVX2.
            unsafe { wide::column_avx2(rows, k, ax.precision, out) };
            continue;
        }
        column(rows, k, ax.precision, 0, out);
    }
    out
}

/// `out` is the bytes from `from` on of the weighted sum of `k.len()` rows.
pub(super) fn column(rows: &[u8], k: &[i16], precision: u32, from: usize, out: &mut [u8]) {
    let len = rows.len() / k.len().max(1);
    for (i, v) in out.iter_mut().enumerate() {
        let sum: i32 = k.iter().enumerate().map(|(j, &k)| i32::from(rows[j * len + from + i]) * i32::from(k)).sum();
        *v = clip8((sum + (1 << (precision - 1))) >> precision);
    }
}

/// The passes written for AVX2. Their caller has seen `vision::cpu::has_avx2`.
#[cfg(all(target_arch = "x86_64", any(not(feature = "openrattle-native"), target_os = "linux")))]
pub(super) mod wide {
    use super::{column, AxisWeights};

    #[cfg(feature = "openrattle-native")]
    unsafe extern "C" {
        /// The first `len / 16 * 16` bytes of the weighted sum of `taps` rows of `len` bytes, rounded at
        /// `precision` (1 to 31) bits and clamped.
        fn gaudium_vision_resize_column_avx2(rows: *const u8, len: usize, k: *const i16, taps: usize, precision: u32, out: *mut u8);
        /// `pixels` windows of a row: window `x` begins at byte `lo[x]` of `row` and has the `each` (not zero)
        /// groups of weights from `w[x * each]` on. Three bytes of `out` a window, rounded as above.
        fn gaudium_vision_resize_row_avx2(
            row: *const u8,
            lo: *const usize,
            w: *const [i16; 4],
            each: usize,
            precision: u32,
            out: *mut u8,
            pixels: usize,
        );
    }

    /// [`column`] for a whole row, 16 bytes and two rows at a time.
    // TODO(rusty-bends-overhaul): every load and store lies inside `rows` and `out`, and the sums are those of `column`.
    #[cfg(not(feature = "openrattle-native"))]
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn column_avx2(rows: &[u8], k: &[i16], precision: u32, out: &mut [u8]) {
        use std::arch::x86_64::*;
        let len = out.len();
        assert_eq!(rows.len(), k.len() * len);
        let whole = len / 16 * 16;
        let shift = _mm_cvtsi32_si128(precision as i32);
        for at in (0..whole).step_by(16) {
            let mut sums = [_mm256_set1_epi32(1 << (precision - 1)); 2];
            for (j, k) in k.chunks(2).enumerate() {
                let [k0, k1] = [k[0], k.get(1).copied().unwrap_or(0)].map(|k| i32::from(k as u16));
                // SAFETY: at + 16 <= len, and the rows 2 j and 2 j + 1 (where it is used) are in `rows`.
                let (a, b) = unsafe {
                    let a = rows.as_ptr().add(2 * j * len + at);
                    let b = if k.len() == 2 { a.add(len) } else { a };
                    (_mm_loadu_si128(a.cast()), _mm_loadu_si128(b.cast()))
                };
                let k = _mm256_set1_epi32(k1 << 16 | k0);
                let low = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(a, b));
                let high = _mm256_cvtepu8_epi16(_mm_unpackhi_epi8(a, b));
                sums[0] = _mm256_add_epi32(sums[0], _mm256_madd_epi16(low, k));
                sums[1] = _mm256_add_epi32(sums[1], _mm256_madd_epi16(high, k));
            }
            let [low, high] = sums.map(|s| _mm256_sra_epi32(s, shift));
            let words = _mm256_permute4x64_epi64::<0xd8>(_mm256_packs_epi32(low, high));
            let bytes = _mm_packus_epi16(_mm256_castsi256_si128(words), _mm256_extracti128_si256::<1>(words));
            // SAFETY: at + 16 <= len.
            unsafe { _mm_storeu_si128(out.as_mut_ptr().add(at).cast(), bytes) };
        }
        column(rows, k, precision, whole, &mut out[whole..]);
    }

    /// [`column`] for a whole row: the whole blocks of 16 bytes in the assembly leaf, the rest plainly.
    // TODO(rusty-bends-overhaul): every load and store lies inside `rows`, `k` and `out`, and the sums are those of `column`.
    #[cfg(feature = "openrattle-native")]
    pub(crate) unsafe fn column_avx2(rows: &[u8], k: &[i16], precision: u32, out: &mut [u8]) {
        let len = out.len();
        assert_eq!(rows.len(), k.len() * len);
        assert!((1..32).contains(&precision));
        let whole = len / 16 * 16;
        // SAFETY: the caller has seen AVX2. The leaf loads the first `whole` bytes of each of the k.len() rows of
        // `len` bytes and the k.len() weights, and stores `whole` bytes.
        unsafe { gaudium_vision_resize_column_avx2(rows.as_ptr(), len, k.as_ptr(), k.len(), precision, out.as_mut_ptr()) };
        column(rows, k, precision, whole, &mut out[whole..]);
    }

    /// The weights of a row in whole groups of four pixels; the ones added are zero.
    pub(crate) struct Quads {
        /// First byte of each window.
        pub(crate) lo: Vec<usize>,
        pub(crate) w: Vec<[i16; 4]>,
        /// Groups of each window.
        pub(crate) each: usize,
        pub(crate) precision: u32,
        /// Bytes of a row that the windows read: the largest `lo + 12 each + 4`.
        pub(crate) reach: usize,
    }

    impl Quads {
        /// Bytes behind a row that `row` may read: a group reads 16 bytes from a pixel of the row on.
        pub(crate) const BEHIND: usize = 16;

        pub(crate) fn of(ax: &AxisWeights, width: usize) -> Self {
            // TODO(rusty-bends-overhaul): every group begins at a pixel of the row, or is dropped here as empty.
            // TODO(rusty-bends-overhaul): `reach` is at least `lo + 12 each + 4` of every window, and at most
            // 3 width + BEHIND.
            let each = ax.n.iter().max().map_or(0, |n| n.div_ceil(4));
            let mut w = vec![[0i16; 4]; ax.lo.len() * each];
            let mut lo = Vec::with_capacity(ax.lo.len());
            let mut reach = 0;
            for x in 0..ax.lo.len() {
                // a window near the end of the row begins earlier, so that its groups stay on the row
                let first = ax.lo[x].min(width.saturating_sub(4 * each));
                for (j, &k) in ax.w[x * ax.ksize..][..ax.n[x]].iter().enumerate() {
                    let at = ax.lo[x] - first + j;
                    w[x * each + at / 4][at % 4] = k;
                }
                lo.push(3 * first);
                reach = reach.max(3 * first + 12 * each + 4);
            }
            Self { lo, w, each, precision: ax.precision, reach }
        }

        /// `row_across` for a row with [`Self::BEHIND`] bytes behind it.
        ///
        /// # Safety
        /// The processor has AVX2.
        pub(crate) unsafe fn row(&self, row: &[u8], out: &mut [u8]) {
            assert!(row.len() >= self.reach);
            // SAFETY: the caller has seen AVX2, and every window ends inside `row`.
            unsafe { row_avx2(&self.lo, &self.w, self.each, self.precision, row, out) }
        }
    }

    /// `row_across` for the windows that begin at the bytes `lo` of a row with [`Quads::BEHIND`] bytes behind it,
    /// each with `each` groups of the weights `w`.
    ///
    /// # Safety
    /// The processor has AVX2.
    // TODO(rusty-bends-overhaul): every load lies inside `row`, and the sums are those of `row_across`.
    #[cfg(not(feature = "openrattle-native"))]
    #[target_feature(enable = "avx2")]
    pub(crate) unsafe fn row_avx2(lo: &[usize], w: &[[i16; 4]], each: usize, precision: u32, row: &[u8], out: &mut [u8]) {
        use std::arch::x86_64::*;
        const Z: i8 = -1;
        let pairs = _mm256_setr_epi8(
            0, Z, 3, Z, 1, Z, 4, Z, 2, Z, 5, Z, Z, Z, Z, Z, //
            6, Z, 9, Z, 7, Z, 10, Z, 8, Z, 11, Z, Z, Z, Z, Z,
        );
        let spread = _mm256_setr_epi8(
            0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, //
            4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7,
        );
        let shift = _mm_cvtsi32_si128(precision as i32);
        let half = _mm_set1_epi32(1 << (precision - 1));
        for ((px, &lo), k) in out.chunks_exact_mut(3).zip(lo).zip(w.chunks_exact(each)) {
            let from = &row[lo..];
            assert!(from.len() >= 12 * each + 4);
            let mut sum = _mm256_setzero_si256();
            for (j, k) in k.iter().enumerate() {
                // SAFETY: 12 j + 16 <= 12 each + 4 <= the bytes of `from`; a group of weights is 8 bytes.
                let (four, k) = unsafe {
                    (_mm_loadu_si128(from.as_ptr().add(12 * j).cast()), _mm_loadl_epi64(k.as_ptr().cast()))
                };
                let four = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(four), pairs);
                let k = _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(k), spread);
                sum = _mm256_add_epi32(sum, _mm256_madd_epi16(four, k));
            }
            let sum = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256::<1>(sum));
            let sum = _mm_sra_epi32(_mm_add_epi32(sum, half), shift);
            let bytes = _mm_packus_epi16(_mm_packs_epi32(sum, sum), sum);
            px.copy_from_slice(&_mm_cvtsi128_si32(bytes).to_le_bytes()[..3]);
        }
    }

    /// The same windows in the assembly leaf, which walks them without a look at `row`'s length.
    ///
    /// # Safety
    /// The processor has AVX2, and every window ends inside `row`: its `lo + 12 each + 4` is at most `row.len()`
    /// ([`Quads::row`] holds the row against [`Quads::reach`], once).
    // TODO(rusty-bends-overhaul): every load lies inside `row`, `lo` and `w`, every store inside `out`, and the sums are those of `row_across`.
    #[cfg(feature = "openrattle-native")]
    pub(crate) unsafe fn row_avx2(lo: &[usize], w: &[[i16; 4]], each: usize, precision: u32, row: &[u8], out: &mut [u8]) {
        assert!(each != 0 && (1..32).contains(&precision));
        assert!(out.len() == 3 * lo.len() && w.len() == each * lo.len());
        // SAFETY: the caller has seen AVX2 and that the windows end inside `row`. For each window the leaf loads
        // its `lo`, 12 each + 4 bytes of `row` from there on and `each` groups of weights, and stores three bytes.
        unsafe { gaudium_vision_resize_row_avx2(row.as_ptr(), lo.as_ptr(), w.as_ptr(), each, precision, out.as_mut_ptr(), lo.len()) };
    }
}

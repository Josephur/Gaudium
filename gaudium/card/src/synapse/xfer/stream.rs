//! A copy into a pinned buffer that goes past the processor's caches.

/// Copies below this use the plain copy.
pub(crate) const STREAM_MIN_BYTES: usize = 16 * 1024;

/// `copy_nonoverlapping` for a destination that is not read again soon (a ring buffer the DMA
/// takes, a cache segment that waits for a later request): the bytes are written with
/// non-temporal stores, so the destination's lines are not first read into the cache. The C
/// library does the same above a size of several megabytes; the pieces of a K/V tile are
/// smaller than that, and measured on the Gaudi 2 host a plain copy of 256 KiB pieces ran at
/// two thirds of the rate of one large copy.
///
/// # Safety
/// As `std::ptr::copy_nonoverlapping`.
pub unsafe fn stream_copy(src: *const u8, dst: *mut u8, len: usize) {
    #[cfg(target_arch = "x86_64")]
    if len >= STREAM_MIN_BYTES {
        // TODO(rusty-bends-overhaul): head + 64 * lines + tail == len and dst + head is aligned.
        let head = (64 - (dst as usize & 63)) & 63;
        let lines = (len - head) / 64;
        let end = head + lines * 64;
        // SAFETY: head <= 63 < len, so at least one whole line fits. The caller
        // provides disjoint ranges and the line loop fences before the tail.
        unsafe {
            std::ptr::copy_nonoverlapping(src, dst, head);
            gaudium_stream_lines(src.add(head), dst.add(head), lines);
            std::ptr::copy_nonoverlapping(src.add(end), dst.add(end), len - end);
        }
        return;
    }
    // SAFETY: the caller's contract.
    unsafe { std::ptr::copy_nonoverlapping(src, dst, len) }
}

// The native library has no non-temporal store or fence intrinsics. Keep the
// ABI limited to disjoint, whole lines with a 64-byte aligned destination.
#[cfg(all(target_arch = "x86_64", feature = "openrattle-native"))]
unsafe extern "C" {
    fn gaudium_stream_lines(src: *const u8, dst: *mut u8, lines: usize);
}

#[cfg(all(target_arch = "x86_64", not(feature = "openrattle-native")))]
#[inline(always)]
unsafe fn gaudium_stream_lines(mut s: *const u8, mut d: *mut u8, lines: usize) {
    use std::arch::x86_64::{
        __m128i, _mm_loadu_si128, _mm_prefetch, _mm_sfence, _mm_stream_si128, _MM_HINT_NTA,
    };
    // SAFETY: each iteration consumes a complete line. The non-faulting
    // prefetch hint can range past the end, so form its address with wrapping_add.
    unsafe {
        for _ in 0..lines {
            _mm_prefetch(s.wrapping_add(512) as *const i8, _MM_HINT_NTA);
            let a = _mm_loadu_si128(s as *const __m128i);
            let b = _mm_loadu_si128(s.add(16) as *const __m128i);
            let c = _mm_loadu_si128(s.add(32) as *const __m128i);
            let e = _mm_loadu_si128(s.add(48) as *const __m128i);
            _mm_stream_si128(d as *mut __m128i, a);
            _mm_stream_si128(d.add(16) as *mut __m128i, b);
            _mm_stream_si128(d.add(32) as *mut __m128i, c);
            _mm_stream_si128(d.add(48) as *mut __m128i, e);
            s = s.add(64);
            d = d.add(64);
        }
        _mm_sfence();
    }
}

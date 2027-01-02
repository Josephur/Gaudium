//! Context radar: how the context is cut into chunks, where their key rows lie, and which summaries are kept.
//!
//! Context radar (`--context-radar`): how the context is cut into chunks, where a chunk's key rows
//! lie in a layer's cache, and which summaries survive from one request to the next.

/// Chunks of `tokens` positions that cover `n` positions.
#[inline]
pub fn rd_chunks_for(n: u64, tokens: u64) -> u64 {
    match tokens {
        0_u64 => 0_u64,
        __rb_n0 @ 1_u64..=u64::MAX => { let tp = __rb_n0 - 1_u64; { let __a = (n).checked_add(tp).expect("a number past 64 bits"); let __b = (1_u64).checked_add(tp).expect("a number past 64 bits"); if __b == 0_u64 { 0_u64 } else { __a / __b } } },
    }
}

/// Whole chunks of `tokens` positions inside the first `valid` positions.
#[inline]
pub fn rd_ready(valid: u64, tokens: u64) -> u64 {
    { let __a = valid; let __b = tokens; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

/// A chunk size the radar takes for a context of `max_ctx` positions: not empty, no more
/// positions than one summary sums (`max_pos`), a divisor of the cache chunk, and no more chunks
/// than the core keeps summaries (`cap`).
#[inline]
pub fn rd_chunk_ok(tokens: u64, max_ctx: u64, cap: u64, kv_chunk: u64, max_pos: u64) -> bool {
    ((((tokens) > (0_u64))) && (((((tokens) <= (max_pos))) && ((((({ let __a = kv_chunk; let __b = tokens; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && (((rd_chunks_for(max_ctx, tokens)) <= (cap))))))))
}

/// Chunks the core may summarise, of `ready` chunks that are whole: no more than the summary
/// buffer holds (`cap`).
#[inline]
pub fn rd_cap(ready: u64, cap: u64) -> u64 {
    (ready).min(cap)
}

/// Bytes of a key plane the open session is asked for, to say that the plane's handle is its own.
pub const RD_KEY_WORD: u64 = 4;

/// How far into its handle, `held_bytes` bytes from `held` on, a key plane of `bytes` bytes at `at` begins.
/// `None`: it does not lie inside the handle, or it is shorter than the word that is read of it.
#[inline]
pub fn rd_key_word(held: u64, held_bytes: u64, at: u64, bytes: u64) -> Option<u64> {
    let offset = at.checked_sub(held)?;
    (bytes >= RD_KEY_WORD && offset <= held_bytes && bytes <= held_bytes - offset).then_some(offset)
}

/// Radar chunks in one cache chunk of `kv_chunk` positions.
#[inline]
pub fn rd_per(kv_chunk: u64, tokens: u64) -> u64 {
    { let __a = kv_chunk; let __b = tokens; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

/// The cache chunk that holds radar chunk `c` (`per` radar chunks in each).
#[inline]
pub fn rd_kv_chunk(c: u64, per: u64) -> u64 {
    { let __a = c; let __b = per; if __b == 0_u64 { 0_u64 } else { __a / __b } }
}

/// First row of radar chunk `c` inside its cache chunk.
#[inline]
pub fn rd_row0(c: u64, per: u64, tokens: u64) -> u64 {
    ({ let __a = c; let __b = per; if __b == 0_u64 { __a } else { __a % __b } }).checked_mul(tokens).expect("a number past 64 bits")
}

/// Space for the retained residual planes followed by one optional query.
/// The caller checks DMA alignment and supplies remaining fixed scratch.
#[inline]
pub fn rd_plane_extent(planes: u64, stride: u64, tail: u64, free: u64) -> Option<u64> {
    let total = planes.checked_mul(stride)?.checked_add(tail)?;
    (stride != 0 && total <= free).then_some(total)
}

#[test]
fn the_planes_and_the_query_must_fit_together() {
    assert_eq!(rd_plane_extent(3, 128, 256, 640), Some(640));
    assert_eq!(rd_plane_extent(3, 128, 256, 639), None);
    assert_eq!(rd_plane_extent(0, 128, 256, 256), Some(256));
    assert_eq!(rd_plane_extent(0, 128, 0, 0), Some(0));
    assert_eq!(rd_plane_extent(1, 0, 0, 1), None);
    assert_eq!(rd_plane_extent(2, u64::MAX, 0, u64::MAX), None);
    assert_eq!(rd_plane_extent(1, u64::MAX, 1, u64::MAX), None);
}

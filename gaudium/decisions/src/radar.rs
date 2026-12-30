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

/// Summaries kept for the next request: the chunks that lie whole inside the common token prefix
/// `lcp` of the two contexts and before the first image position of either (`first_image`), and
/// were summarised (`done`).
#[inline]
pub fn rd_keep(lcp: u64, first_image: u64, done: u64, tokens: u64) -> u64 {
    (done).min({ let __a = (lcp).min(first_image); let __b = tokens; if __b == 0_u64 { 0_u64 } else { __a / __b } })
}

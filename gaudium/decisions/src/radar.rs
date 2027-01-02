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

/// Bytes of the rounded-up live BF16 key view when the radar can read a lane's trunk K cache
/// directly, or `0` to fall back to a dedicated mirror.
///
/// Returns `padded_rows * row_bytes` when `bf16` is true, `groups == 1`, `context_rows`,
/// `chunk_rows`, and `row_bytes` are positive, `context_rows` rounded up to a whole multiple of
/// `chunk_rows` fits inside `capacity_rows`, and the cache capacity byte extent
/// (`capacity_rows * row_bytes`) fits in `u64`; returns `0` otherwise.
///
/// Assumptions: the caller binds `k_cache.subspan(0, bytes)` only on a lane whose backing K cache
/// holds `capacity_rows` contiguous BF16 rows of `row_bytes` bytes laid out as one radar group.
#[inline]
pub fn rd_live_key_bytes(
    bf16: bool,
    groups: u64,
    context_rows: u64,
    capacity_rows: u64,
    chunk_rows: u64,
    row_bytes: u64,
) -> u64 {
    if !bf16
        || groups != 1
        || context_rows == 0
        || chunk_rows == 0
        || row_bytes == 0
        || context_rows > capacity_rows
    {
        return 0;
    }
    let Some(padded) = context_rows.checked_next_multiple_of(chunk_rows) else {
        return 0;
    };
    if padded > capacity_rows || capacity_rows.checked_mul(row_bytes).is_none() {
        return 0;
    }
    padded.checked_mul(row_bytes).unwrap_or(0)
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

#[test]
fn live_key_view_requires_bf16_single_group_and_padded_capacity_fit() {
    // Nano 1M: exact multiple of 1,024 rows at 512 B/row.
    assert_eq!(rd_live_key_bytes(true, 1, 1_048_576, 1_048_576, 1_024, 512), 536_870_912);
    // DSA-128 capacity (8,320) cannot hold the 1,024-padded radar view (9,216) -> fallback 0.
    assert_eq!(rd_live_key_bytes(true, 1, 8_320, 8_320, 1_024, 512), 0);
    assert_eq!(rd_live_key_bytes(true, 1, 8_320, 9_216, 1_024, 512), 9_216 * 512);
    assert_eq!(rd_live_key_bytes(true, 1, 1, 1_024, 1_024, 512), 1_024 * 512);
    assert_eq!(rd_live_key_bytes(true, 1, 1, 1_023, 1_024, 512), 0);
    // Non-BF16, multi-group (Flash groups=2), zero geometry, and overflow all fall back to 0.
    assert_eq!(rd_live_key_bytes(false, 1, 8_192, 8_192, 1_024, 512), 0);
    assert_eq!(rd_live_key_bytes(true, 0, 8_192, 8_192, 1_024, 512), 0);
    assert_eq!(rd_live_key_bytes(true, 2, 8_192, 8_192, 1_024, 512), 0);
    assert_eq!(rd_live_key_bytes(true, 1, 0, 8_192, 1_024, 512), 0);
    assert_eq!(rd_live_key_bytes(true, 1, 8_192, 0, 1_024, 512), 0);
    assert_eq!(rd_live_key_bytes(true, 1, 8_192, 8_192, 0, 512), 0);
    assert_eq!(rd_live_key_bytes(true, 1, 8_192, 8_192, 1_024, 0), 0);
    assert_eq!(rd_live_key_bytes(true, 1, 8_193, 8_192, 1_024, 512), 0);
    assert_eq!(rd_live_key_bytes(true, 1, u64::MAX, u64::MAX, 1_024, 1), 0);
    assert_eq!(rd_live_key_bytes(true, 1, 1_024, u64::MAX, 1_024, 512), 0);
    assert_eq!(rd_live_key_bytes(true, 1, 1_024, u64::MAX, u64::MAX, 1), u64::MAX);
    assert_eq!(rd_live_key_bytes(true, 1, 1_024, u64::MAX / 512, 1_024, 512), 1_024 * 512);
    assert_eq!(rd_live_key_bytes(true, 1, 1_024, u64::MAX / 512 + 1, 1_024, 512), 0);

    let rows = [0, 1, 128, 1_023, 1_024, 1_025, 8_320, 9_216, u64::MAX];
    let chunks = [0, 1, 128, 1_024, u64::MAX];
    let widths = [0, 1, 512, u64::MAX];
    for bf16 in [false, true] {
        for groups in [0, 1, 2] {
            for ctx in rows {
                for cap in rows {
                    for chunk in chunks {
                        for row in widths {
                            let got = rd_live_key_bytes(bf16, groups, ctx, cap, chunk, row);
                            if got > 0 {
                                assert!(bf16 && groups == 1 && ctx > 0 && chunk > 0 && row > 0);
                                assert_eq!(got % row, 0);
                                let padded = got / row;
                                assert!(padded >= ctx && padded <= cap && padded % chunk == 0);
                                assert!(cap.checked_mul(row).is_some_and(|lim| got <= lim));
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Acknowledge the end on exactly the stages that saw this request.
/// Before Begin, only a successful key prefill creates an owner obligation.
#[inline]
pub fn rd_observer_end(prepared: bool, begun: bool, owner: bool) -> bool {
    begun || (prepared && owner)
}

#[test]
fn key_prefill_end_only_goes_to_started_stages() {
    for owner in [false, true] {
        assert!(!rd_observer_end(false, false, owner));
        assert_eq!(rd_observer_end(true, false, owner), owner);
        assert!(rd_observer_end(false, true, owner));
        assert!(rd_observer_end(true, true, owner));
    }
}

/// Physical key group for a logical radar head. An MQA reader may split
/// the queries into groups while all of them read the same key rows.
#[inline]
pub fn rd_key_head(head: u64, query_groups: u64, key_groups: u64) -> Option<u64> {
    if head >= query_groups {
        None
    } else if key_groups == query_groups {
        Some(head)
    } else if key_groups == 1 {
        Some(0)
    } else {
        None
    }
}

#[test]
fn a_radar_head_may_share_one_key_or_read_its_own() {
    assert_eq!(rd_key_head(1, 2, 1), Some(0));
    assert_eq!(rd_key_head(1, 2, 2), Some(1));
    assert_eq!(rd_key_head(1, 2, 3), None);
    assert_eq!(rd_key_head(1, 3, 2), None);
    assert_eq!(rd_key_head(2, 2, 1), None);
    assert_eq!(rd_key_head(0, 1, 0), None);
    assert_eq!(rd_key_head(0, 0, 0), None);
}

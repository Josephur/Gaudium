//! Alignment, tensor shapes, the lane order of packed rows and the bounds of a draft tree.

#[inline]
pub(crate) fn align_up_rem_if(x: u64, align: u64, rem: u64, rem_is_zero: bool) -> u64 {
    match rem_is_zero {
        true => x,
        false => (x).checked_add((align).saturating_sub(rem)).expect("a number past 64 bits"),
    }
}

#[inline]
fn align_up_rem_if_or_none(x: u64, align: u64, rem: u64, rem_is_zero: bool) -> Option<u64> {
    Some(match rem_is_zero {
        true => x,
        false => (x).checked_add((align).saturating_sub(rem))?,
    })
}

#[inline]
pub(crate) fn align_up_if(x: u64, align: u64, align_is_zero: bool) -> u64 {
    match align_is_zero {
        true => x,
        false => align_up_rem_if(x, align, { let __a = x; let __b = align; if __b == 0_u64 { __a } else { __a % __b } }, (({ let __a = x; let __b = align; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))),
    }
}

#[inline]
fn align_up_if_or_none(x: u64, align: u64, align_is_zero: bool) -> Option<u64> {
    Some(match align_is_zero {
        true => x,
        false => align_up_rem_if_or_none(x, align, { let __a = x; let __b = align; if __b == 0_u64 { __a } else { __a % __b } }, (({ let __a = x; let __b = align; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64)))?,
    })
}

/// Safe upward alignment (div-by-zero safe: align == 0 returns x).
#[inline]
pub fn align_up(x: u64, align: u64) -> u64 {
    align_up_if(x, align, ((align) == (0_u64)))
}

#[inline]
pub(crate) fn align_up_or_none(x: u64, align: u64) -> Option<u64> {
    Some(align_up_if_or_none(x, align, ((align) == (0_u64)))?)
}

#[inline]
pub fn align128(x: u64) -> u64 {
    align_up(x, 128_u64)
}

/// Deinterleaved 128-lane order: even -> c/2, odd -> 64 + c/2.
#[inline]
pub(crate) fn lane128_if(half: u64, is_even: bool) -> u64 {
    match is_even {
        true => half,
        false => (64_u64).checked_add(half).expect("a number past 64 bits"),
    }
}

#[inline]
pub fn lane128(c: u64) -> u64 {
    lane128_if({ let __a = { let __a = c; let __b = 128_u64; if __b == 0_u64 { __a } else { __a % __b } }; let __b = 2_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } }, (({ let __a = { let __a = c; let __b = 128_u64; if __b == 0_u64 { __a } else { __a % __b } }; let __b = 2_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64)))
}

#[inline]
pub fn lane256(c: u64) -> u64 {
    (({ let __a = c; let __b = 128_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } }).checked_mul(128_u64).expect("a number past 64 bits")).checked_add(lane128(c)).expect("a number past 64 bits")
}

/// FP8 KV V-row permutation within each 128-row block.
#[inline]
pub(crate) fn kv8_vpos128_if(i: u64, j: u64, low_pair: bool) -> u64 {
    match low_pair {
        true => ((2_u64).checked_mul(i).expect("a number past 64 bits")).checked_add(j).expect("a number past 64 bits"),
        false => (64_u64).checked_add(((2_u64).checked_mul(i).expect("a number past 64 bits")).checked_add((j).saturating_sub(2_u64)).expect("a number past 64 bits")).expect("a number past 64 bits"),
    }
}

#[inline]
pub fn kv8_vpos128(q: u64) -> u64 {
    kv8_vpos128_if({ let __a = { let __a = q; let __b = 128_u64; if __b == 0_u64 { __a } else { __a % __b } }; let __b = 4_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } }, { let __a = { let __a = q; let __b = 128_u64; if __b == 0_u64 { __a } else { __a % __b } }; let __b = 4_u64; if __b == 0_u64 { __a } else { __a % __b } }, (({ let __a = { let __a = q; let __b = 128_u64; if __b == 0_u64 { __a } else { __a % __b } }; let __b = 4_u64; if __b == 0_u64 { __a } else { __a % __b } }) < (2_u64)))
}

#[inline]
pub fn kv8_vpos(q: u64) -> u64 {
    (({ let __a = q; let __b = 128_u64; if __b == 0_u64 { 0_u64 } else { __a / __b } }).checked_mul(128_u64).expect("a number past 64 bits")).checked_add(kv8_vpos128(q)).expect("a number past 64 bits")
}

#[inline]
pub fn gqa_dims_valid(n_heads: u64, n_kv_heads: u64, head_dim: u64) -> bool {
    ((((n_kv_heads) > (0_u64))) && (((((n_heads) > (0_u64))) && ((((({ let __a = n_heads; let __b = n_kv_heads; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && (((((head_dim) == (128_u64))) || (((head_dim) == (256_u64))))))))))
}

#[inline]
pub fn gdn_dims_valid(k_heads: u64, v_heads: u64, conv_k: u64) -> bool {
    ((((k_heads) > (0_u64))) && (((((v_heads) > (0_u64))) && (((((v_heads) <= (64_u64))) && ((((({ let __a = v_heads; let __b = k_heads; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && (((conv_k) == (4_u64))))))))))
}

#[inline]
pub fn hidden_dims_valid(hidden: u64, vocab: u64) -> bool {
    ((((hidden) > (0_u64))) && (((((hidden) <= (6144_u64))) && ((((({ let __a = hidden; let __b = 256_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && (((((vocab) > (0_u64))) && ((({ let __a = vocab; let __b = 128_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))))))))
}

#[inline]
pub fn moe_dims_valid(ne: u64, ek: u64, ef: u64) -> bool {
    ((((ne) > (0_u64))) && (((((ne) <= (512_u64))) && ((((({ let __a = ne; let __b = 128_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))) && (((((ek) > (0_u64))) && (((((ek) <= (12_u64))) && (((((ek) <= (ne))) && (((((ef) > (0_u64))) && ((({ let __a = ef; let __b = 128_u64; if __b == 0_u64 { __a } else { __a % __b } }) == (0_u64))))))))))))))))
}

/// Rows of a context ring: whole 128-row blocks that hold a sliding window, the rows one context
/// pass may write past the cursor, and the guard that keeps the two swept slot ranges apart.
#[inline]
pub fn ds_ring_rows(window: u64, pass_rows: u64, guard: u64) -> u64 {
    align128(((window).checked_add(pass_rows).expect("a number past 64 bits")).checked_add(guard).expect("a number past 64 bits"))
}

#[inline]
pub(crate) fn ds_ring_pick_if(rows: u64, use_ring: bool) -> u64 {
    match use_ring {
        true => rows,
        false => 0_u64,
    }
}

/// Rows of the rings to keep, 0 = linear caches (one row per context position): rings need their
/// kernels, a window shorter than the context, and fewer rows than a linear cache has.
#[inline]
pub fn ds_ring_pick(have_ring: bool, window: u64, lmax: u64, rows: u64) -> u64 {
    ds_ring_pick_if(rows, ((have_ring) && (((((window) < (lmax))) && (((rows) < (lmax)))))))
}

#[inline]
pub(crate) fn ds_ctx_rows_if(ring: u64, lmax: u64, linear: bool) -> u64 {
    match linear {
        true => lmax,
        false => (ring).min(lmax),
    }
}

/// Rows of one context cache: the ring's (never more than a linear cache's), or with no ring
/// (`ring` = 0) one per context position.
#[inline]
pub fn ds_ctx_rows(ring: u64, lmax: u64) -> u64 {
    ds_ctx_rows_if(ring, lmax, ((ring) == (0_u64)))
}

#[inline]
pub(crate) fn ds_draft_rows_if(asked: u64, vocab: u64, every_row: bool) -> u64 {
    match every_row {
        true => vocab,
        false => asked,
    }
}

#[inline]
pub fn ds_draft_rows(asked: u64, vocab: u64, fp8_head: bool) -> u64 {
    ds_draft_rows_if(asked, vocab, ((fp8_head) && (((asked) == (0_u64)))))
}

/// Rows at the end of a shortened draft vocabulary for the control tokens from the lowest EOS id on.
pub const DS_DRAFT_TAIL: u64 = 128;

/// The token whose weights row `row` of a draft vocabulary of `rows` rows holds: the lowest ids, and in the last
/// [`DS_DRAFT_TAIL`] rows the block of control tokens from the lowest EOS id `eos` on, when that block ends beyond the
/// rows. A list of every row is in id order whatever the ids of its control tokens are: nothing maps its rows back.
// Its twin `token` in `gaudium/rattle/rt/src/safety/draft_head.rt` is proved: a list of the whole vocabulary is in id
// order, and every row of a shorter one holds a token of the vocabulary.
#[inline]
pub fn ds_draft_token(row: u64, rows: u64, vocab: u64, eos: Option<u64>) -> u64 {
    let Some(first) = rows.checked_sub(DS_DRAFT_TAIL).filter(|_| rows < vocab) else { return row };
    match eos {
        Some(eos) if eos > first && eos < vocab && row >= first => eos + (row - first).min(vocab - 1 - eos),
        _ => row,
    }
}

/// Whether a block drafter reads the FP8 output matrix of its target instead of copies of its own: for its proposals
/// and for the base scores of their candidates. Both sides hold FP8 codes with a power of two per row (`target_fp8`,
/// `draft_fp8`), which makes them the same bytes, and the drafter proposes from every row (`rows` of `vocab`), whose
/// order is then that of the ids ([`ds_draft_token`]), so that a row's number is its token's id in both. A candidate is
/// an `i32`: a row, or `i32::MAX` where the scores were no numbers, which is never a row.
// Its twin `shares` in `gaudium/rattle/rt/src/safety/draft_head.rt` is proved: `true` only with both formats FP8 and
// `0 < rows == vocab <= i32::MAX`, so a candidate below `rows` is a row of the shared matrix and the mark for none is not.
// `tests/rattle/` compares the two.
#[inline]
pub fn ds_shares_head(target_fp8: bool, draft_fp8: bool, rows: u64, vocab: u64) -> bool {
    target_fp8 && draft_fp8 && rows == vocab && rows > 0 && vocab <= i32::MAX as u64
}

/// Does the draft readout need the row-to-token map? Today: a non-empty proper subset of the
/// rows (the lowest ids plus a control-token block, so a row index is not a token id).
#[inline]
pub fn ds_draft_mapped(nvd: u64, vocab: u64) -> bool {
    ((((nvd) > (0_u64))) && (((nvd) < (vocab))))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A shorter list has the control tokens at its end. A whole one is in id order, also where a lowest EOS id among
    /// the last 127 would put the block past the end.
    #[test]
    fn a_whole_draft_vocabulary_is_in_id_order() {
        let list = |rows: u64, vocab: u64, eos| (0..rows).map(|r| ds_draft_token(r, rows, vocab, eos)).collect::<Vec<_>>();
        for vocab in [1, 127, 128, 129, 1024] {
            let order: Vec<u64> = (0..vocab).collect();
            for eos in (0..vocab + 2).map(Some).chain([None, Some(u64::MAX)]) {
                assert_eq!(list(vocab, vocab, eos), order, "{vocab} {eos:?}");
            }
        }
        assert_eq!(ds_draft_token(151_808, 151_936, 151_936, Some(151_900)), 151_808);
        let short = list(512, 1024, Some(1000));
        assert_eq!((short[383], short[384], short[407], short[408], short[511]), (383, 1000, 1023, 1023, 1023));
        // (a block that lies inside the lowest ids, and lists too short for one)
        assert_eq!(list(512, 1024, Some(384)), (0..512).collect::<Vec<_>>());
        assert_eq!(list(100, 1024, Some(1000)), (0..100).collect::<Vec<_>>());
    }

    #[test]
    fn only_two_fp8_sides_over_every_row_share_the_output_matrix() {
        let edges = [0, 1, 98_304, 248_319, 248_320, 248_321, u64::MAX];
        for rows in edges {
            for vocab in edges {
                for (target, draft) in [(false, false), (false, true), (true, false), (true, true)] {
                    let shared = ds_shares_head(target, draft, rows, vocab);
                    assert_eq!(shared, target && draft && rows == vocab && (1..1 << 31).contains(&rows), "{target} {draft} {rows} {vocab}");
                    // a shared matrix needs no map from its rows to token ids
                    assert!(!shared || !ds_draft_mapped(rows, vocab));
                }
            }
        }
    }
}

//! Attention that goes through the K/V caches page by page: whether every launch reaches its elements with the signed
//! 32-bit offsets a kernel has.

/// The most elements of a tensor a kernel addresses.
#[inline]
pub fn pga_most() -> u64 {
    i32::MAX as u64
}

/// Elements of a unit's scores, and of its probabilities: `rows` rows of one query head against a page of `page` keys.
#[inline]
pub fn pga_score_elements(rows: u64, page: u64) -> Option<u64> {
    rows.checked_mul(page)
}

/// Elements from the first to the last bias a unit reads: `window` in each of its `rows` rows, which lie `beside`
/// windows apart.
#[inline]
pub fn pga_bias_elements(rows: u64, beside: u64, window: u64) -> Option<u64> {
    rows.checked_sub(1)?.checked_mul(beside.checked_mul(window)?)?.checked_add(window)
}

/// Elements the merge of `pages` pages reads of one input: `each` a row of each of `heads` query heads and page.
#[inline]
pub fn pga_merge_elements(each: u64, rows: u64, heads: u64, pages: u64) -> Option<u64> {
    each.checked_mul(rows)?.checked_mul(heads)?.checked_mul(pages)
}

/// Whether a kernel reaches every element of a tensor of `elements` (`None`: more than 64 bits count).
#[inline]
pub fn pga_reaches(elements: Option<u64>) -> bool {
    match elements {
        Some(n) => 0 < n && n <= pga_most(),
        None => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_limit_is_the_last_offset_of_a_signed_word() {
        let most = pga_most();
        assert!(pga_reaches(Some(most)) && !pga_reaches(Some(most + 1)) && !pga_reaches(Some(0)) && !pga_reaches(None));
        assert_eq!(pga_score_elements(512, 4096), Some(2_097_152));
        // rows r and r + 1 of a head begin `beside * window` apart, the last one ends with its window
        assert_eq!(pga_bias_elements(3, 4, 32), Some(2 * 4 * 32 + 32));
        assert_eq!((pga_bias_elements(0, 4, 32), pga_bias_elements(u64::MAX, 4, 32)), (None, None));
        assert_eq!((pga_merge_elements(128, 1024, 24, 64), pga_merge_elements(1 << 40, 1 << 40, 1, 1)), (Some(201_326_592), None));
    }
}

//! The K/V chunk counts a context has recipes for.
//!
//! A step recipe with full attention reads a fixed number of 4,096-row K/V chunks, so a context
//! needs one recipe per chunk count it runs at. Up to [`FINE_CHUNKS`] every count has its own
//! (262,144 rows: nothing is read that is not needed). Past that the counts are spaced by 1/16 of
//! the power of two below them: a step reads at most that share of chunks past its last row, the
//! softmax masks them (a chunk past the cursor gets weight zero), and a million tokens take 96
//! counts in place of 256.
// TODO(rusty-bends-overhaul): recipe_chunks(need, max) >= need for need <= max, and it is one of
// recipe_chunk_counts(max).

/// Chunk counts up to this one each have their own recipes.
pub const FINE_CHUNKS: u64 = 64;

/// The chunk count of the recipe that covers `need` chunks in a context of `max` chunks: the
/// smallest of [`recipe_chunk_counts`] that is at least `need`, and at most `max`.
pub fn recipe_chunks(need: u64, max: u64) -> u64 {
    let need = need.max(1);
    let up = if need <= FINE_CHUNKS {
        need
    } else {
        // 4 in (64, 128], 8 in (128, 256], 16 in (256, 512], ..
        let step = (FINE_CHUNKS / 16) << ((need - 1) / FINE_CHUNKS).ilog2();
        need.next_multiple_of(step)
    };
    up.min(max.max(1))
}

/// Every chunk count a context of `max` chunks has recipes for, rising.
pub fn recipe_chunk_counts(max: u64) -> Vec<u64> {
    let mut v: Vec<u64> = (1..=max).map(|need| recipe_chunks(need, max)).collect();
    v.dedup();
    v
}

/// The largest of [`recipe_chunk_counts`] that is at most `limit` (0: none).
pub fn recipe_chunks_within(limit: u64, max: u64) -> u64 {
    recipe_chunk_counts(max).into_iter().take_while(|&n| n <= limit).last().unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_count_up_to_64_has_its_own_recipe() {
        for max in 1..=FINE_CHUNKS {
            assert_eq!(recipe_chunk_counts(max), (1..=max).collect::<Vec<_>>());
            for need in 0..=max + 3 {
                assert_eq!(recipe_chunks(need, max), need.clamp(1, max));
            }
        }
    }

    #[test]
    fn longer_contexts_take_coarser_counts() {
        // 1,000,000 rows round up to 245 chunks, 1,048,576 are 256
        let v = recipe_chunk_counts(245);
        assert_eq!(v.len(), 64 + 16 + 15);
        assert_eq!(&v[62..68], &[63, 64, 68, 72, 76, 80]);
        assert_eq!(&v[v.len() - 4..], &[224, 232, 240, 245]);
        assert_eq!(recipe_chunk_counts(256).len(), 96);
        assert_eq!(recipe_chunks(65, 256), 68);
        assert_eq!(recipe_chunks(128, 256), 128);
        assert_eq!(recipe_chunks(129, 256), 136);
        assert_eq!(recipe_chunks(256, 256), 256);
        assert_eq!(recipe_chunks(257, 512), 272);
    }

    #[test]
    fn a_count_covers_its_rows_and_is_one_of_the_list() {
        for max in [1u64, 2, 31, 64, 65, 66, 100, 245, 247, 256, 500] {
            let v = recipe_chunk_counts(max);
            assert!(v.windows(2).all(|w| w[0] < w[1]), "rising at {max}");
            assert_eq!(*v.last().unwrap(), max, "the whole context has a recipe");
            for need in 1..=max {
                let n = recipe_chunks(need, max);
                assert!(n >= need && n <= max, "need {need} of {max}: {n}");
                assert!(v.contains(&n), "need {need} of {max}: {n}");
                // at most 1/16 of the chunks lie past the last row
                assert!(need <= FINE_CHUNKS || (n - need) * 16 < need, "need {need} of {max}: {n}");
                // nothing smaller on the list would do
                assert!(!v.iter().any(|&m| m >= need && m < n), "need {need} of {max}: {n}");
            }
        }
    }

    #[test]
    fn a_limit_takes_the_largest_count_below_it() {
        assert_eq!(recipe_chunks_within(0, 64), 0);
        assert_eq!(recipe_chunks_within(10, 64), 10);
        assert_eq!(recipe_chunks_within(99, 64), 64);
        assert_eq!(recipe_chunks_within(71, 245), 68);
        assert_eq!(recipe_chunks_within(244, 245), 240);
        assert_eq!(recipe_chunks_within(245, 245), 245);
    }
}

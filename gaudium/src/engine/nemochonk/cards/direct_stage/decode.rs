//! Decode steps: the cached decode programs and the block loop of a lane's rows.

mod cached;
mod lane_rows;
mod packed;
#[cfg(test)]
pub(in crate::engine::nemochonk::cards) use lane_rows::packed_prompt_segments;


use super::*;

/// Retention limits for programs that alternate between ordinary and speculative steps.
pub(super) struct WritingLimits {
    pub scalar_pages: usize,
    pub packed_entries: usize,
    pub mtp_entries: usize,
}

// TODO(proof #1217): additional entries grant no command pages. Only a multi-stage
// wide pool may restore the scalar share while retaining the larger packed share.
pub(super) fn writing_limits(lanes: usize, stages: usize, wide: bool, packed: bool) -> WritingLimits {
    let (scalar_pages, packed_pages) = trunk_page_shares(lanes);
    let shared = packed && lanes > PACKED_MAX_LANES;
    let expanded = shared && stages > 1 && wide;
    let mtp_entries = MtpProgramKey::capacity_for_lanes(lanes);
    // A resident program costs at least one page. Use the page budgets as
    // entry ceilings so small programs survive until the page-based LRU trims them.
    WritingLimits {
        scalar_pages: if !shared {
            usize::MAX
        } else if expanded {
            DEFAULT_PACKED_MAX_COMMAND_PAGES
        } else {
            scalar_pages
        },
        packed_entries: if expanded { packed_pages } else { DEFAULT_PACKED_CACHE_CAPACITY },
        mtp_entries: if expanded { mtp_entries.max(DEFAULT_PACKED_MAX_COMMAND_PAGES / 2) } else { mtp_entries },
    }
}

#[test]
fn wide_pipeline_writing_limits_preserve_common_and_single_card_policies() {
    for lanes in 1..=16 {
        for (stages, wide, packed) in [(1, true, true), (4, false, true), (4, true, false), (4, true, true)] {
            let limits = writing_limits(lanes, stages, wide, packed);
            let (scalar, pairs) = trunk_page_shares(lanes);
            if stages == 4 && wide && packed && lanes > PACKED_MAX_LANES {
                assert_eq!(limits.scalar_pages, DEFAULT_PACKED_MAX_COMMAND_PAGES);
                assert_eq!(limits.packed_entries, pairs);
                assert_eq!(limits.mtp_entries, DEFAULT_PACKED_MAX_COMMAND_PAGES / 2);
            } else {
                assert_eq!(limits.scalar_pages, if packed && lanes > PACKED_MAX_LANES { scalar } else { usize::MAX });
                assert_eq!(limits.packed_entries, DEFAULT_PACKED_CACHE_CAPACITY);
                assert_eq!(limits.mtp_entries, MtpProgramKey::capacity_for_lanes(lanes));
            }
        }
    }
}

/// Trim cold scalar and draft variants by their actual command cost. Each
/// class may temporarily exceed its share for a single large program or a
/// pinned launch. The session remains the hard limit for every allocation.
// TODO(proof #1217): charge each resident DAG once, and release only idle, unpinned, unspared victims.
#[allow(clippy::too_many_arguments)]
pub(super) fn retain_program<K: Copy + Ord, V>(
    cache: &mut PreparedProgramCache<K, V>,
    flight: &SramFlightGuard,
    key: K,
    value: V,
    beside: &[K],
    target: usize,
    pages: impl Fn(&V) -> usize,
    mut release: impl FnMut(V),
) -> Result<(), (V, String)> {
    if target != usize::MAX {
        let mut used = cache.iter().map(|(_, v)| pages(v)).sum::<usize>();
        let budget = target.saturating_sub(pages(&value));
        if let Err(e) = cache.make_room_if_idle(
            flight, beside, &mut used, |&n| n <= budget,
            |n, old| {
                *n -= pages(&old);
                release(old);
            },
        ) {
            return Err((value, e));
        }
    }
    cache.try_insert_preferring_if_idle(flight, key, value, beside, |_| true, release).map(drop)
}

#[cfg(test)]
mod residency;

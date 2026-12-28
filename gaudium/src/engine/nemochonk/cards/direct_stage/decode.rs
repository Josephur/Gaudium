//! Decode steps: the cached decode programs and the block loop of a lane's rows.

mod cached;
mod lane_rows;
mod packed;
#[cfg(test)]
pub(in crate::engine::nemochonk::cards) use lane_rows::packed_prompt_segments;


use super::*;

/// Trim cold scalar and draft variants by their actual command cost. Each
/// class may temporarily exceed its share for a single large program or a
/// pinned launch. The session remains the hard limit for every allocation.
// TODO(rusty-bends-overhaul): charge each resident DAG once, and release only idle, unpinned, unspared victims.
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

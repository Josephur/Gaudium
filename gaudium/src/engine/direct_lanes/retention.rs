//! Load-time sizing for lanes that keep a contiguous copy of their overwritten
//! state at every position. A shelf also holds whole chunks of each cache.
//! The family chooses cache order, alignment and where the state copies go.
use super::LaneKeep;
use g2cf_exec::arena::Span;

pub(crate) struct Retention {
    /// Index of the first shelf's state, or the end if no shelves were requested.
    pub(crate) lane_places: usize,
    places: usize,
    state_bytes: u64,
    shelf_chunks: u64,
    shelves: u64,
}

const OVERFLOW: &str = "Direct lane prefix retention exceeds the addressable size";

impl LaneKeep {
    // TODO(rusty-bends-overhaul): every lane has its own slots followed by one position per shelf, without count overflow.
    pub(crate) fn retention(self, lanes: u64, state_bytes: u64, chunk_rows: u64) -> Result<Retention, &'static str> {
        if chunk_rows == 0 {
            return Err("Direct lane cache chunks must contain rows");
        }
        if lanes != 0 && self.slots > (u64::MAX - self.shelves) / lanes {
            return Err(OVERFLOW);
        }
        let places = self.places(lanes);
        places.checked_mul(state_bytes).ok_or(OVERFLOW)?;
        Ok(Retention {
            lane_places: usize::try_from(places - self.shelves).map_err(|_| OVERFLOW)?,
            places: usize::try_from(places).map_err(|_| OVERFLOW)?,
            state_bytes,
            shelf_chunks: self.rows.div_ceil(chunk_rows),
            shelves: self.shelves,
        })
    }
}

impl Retention {
    /// Bytes of one cache on one shelf, given its own chunk width.
    // TODO(rusty-bends-overhaul): each shelf covers all requested rows rounded up to whole chunks of this cache.
    pub(crate) fn cache_bytes(&self, chunk_bytes: u64) -> Result<u64, &'static str> {
        self.shelf_chunks.checked_mul(chunk_bytes).ok_or(OVERFLOW)
    }

    /// Bytes needed when the family packs everything together without gaps.
    // TODO(rusty-bends-overhaul): all state copies and all caches of every shelf fit in the returned size.
    pub(crate) fn packed_bytes(&self, mut caches: impl Iterator<Item = u64>) -> Result<u64, &'static str> {
        let state = self.state_bytes * self.places as u64;
        let shelf = caches.try_fold(0u64, u64::checked_add).ok_or(OVERFLOW)?;
        shelf.checked_mul(self.shelves).and_then(|n| n.checked_add(state)).ok_or(OVERFLOW)
    }

    /// Named layouts reserve the copies before their addresses are known.
    // TODO(rusty-bends-overhaul): one complete state per position, in lane then shelf order.
    pub(crate) fn state_sizes(&self) -> impl ExactSizeIterator<Item = u64> {
        std::iter::repeat_n(self.state_bytes, self.places)
    }

    // TODO(rusty-bends-overhaul): take receives each size in order, stopping on error.
    pub(crate) fn states<E>(&self, take: impl FnMut(u64) -> Result<Span, E>) -> Result<Vec<Span>, E> {
        self.state_sizes().map(take).collect()
    }
}

/// A mark of ordered places for the fixtures of the families: another order, offset or size gives another mark.
#[cfg(test)]
pub(crate) fn mark(places: impl IntoIterator<Item = (u64, u64)>) -> u64 {
    let bytes = places.into_iter().flat_map(|(at, bytes)| [at, bytes]).flat_map(u64::to_le_bytes);
    bytes.fold(0xcbf2_9ce4_8422_2325, |h, b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::arena::Arena;

    #[test]
    fn lane_positions_precede_shelves_with_whole_asymmetric_cache_chunks() {
        let keep = LaneKeep { slots: 2, shelves: 3, rows: 513 };
        let plan = keep.retention(4, 128, 512).unwrap();
        assert_eq!(plan.lane_places, 8);
        assert!(plan.state_sizes().eq([128; 11]));
        let caches = [1024, 512].map(|n| plan.cache_bytes(n).unwrap());
        assert_eq!(caches, [2048, 1024]);
        let total = plan.packed_bytes(caches.into_iter()).unwrap();
        assert_eq!(total, 11 * 128 + 3 * (2048 + 1024));
        let mut arena = Arena::hbm(0x1001_6000_8000_0000, total).unwrap();
        let spans = plan.states(|n| arena.persistent(n, 128)).unwrap();
        assert_eq!(spans.len(), 11);
        for (i, span) in spans.iter().enumerate() {
            assert_eq!(span.bytes(), 128);
            assert_eq!(span.address(), arena.backing().address() + i as u64 * 128);
        }
        let mut calls = 0;
        let result = plan.states(|_| {
            calls += 1;
            if calls == 3 {
                Err("full")
            } else {
                Ok(spans[calls - 1])
            }
        });
        assert_eq!(result.unwrap_err(), "full");
        assert_eq!(calls, 3);
    }

    #[test]
    fn disabled_retention_needs_no_space_and_invalid_sizes_are_refused() {
        let none = LaneKeep::default().retention(2, 128, 512).unwrap();
        assert_eq!(none.packed_bytes([0].into_iter()).unwrap(), 0);
        assert!(none.states::<()>(|_| unreachable!()).unwrap().is_empty());
        let keep = LaneKeep { slots: 1, shelves: 2, rows: 1024 };
        assert!(keep.retention(1, 1, 0).is_err());
        assert!(keep.retention(u64::MAX, 1, 512).is_err());
        assert!(keep.retention(1, u64::MAX, 512).is_err());
        let plan = keep.retention(1, 128, 512).unwrap();
        assert!(plan.cache_bytes(u64::MAX).is_err());
        for sizes in [[u64::MAX, 1], [u64::MAX, 0], [u64::MAX / 2, 0]] {
            assert!(plan.packed_bytes(sizes.into_iter()).is_err());
        }
    }
}

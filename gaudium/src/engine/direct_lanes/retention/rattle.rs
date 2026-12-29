//! The sizes of a load, asked of the library in Rattle: the only file that names `gaudium_rattle::retention`.
use super::{LaneKeep, Refused, Sized};
use gaudium_rattle::retention as rt;

pub(super) fn sized_in_rattle(keep: LaneKeep, lanes: u64, state_bytes: u64, chunk_rows: u64, chunk_bytes: &[u64]) -> Result<Sized, Refused> {
    match rt::plan(keep.slots, keep.shelves, keep.rows, lanes, state_bytes, chunk_rows, chunk_bytes) {
        Ok(rt::Sized { lane_places, places, caches, packed }) => Ok(Sized { lane_places, places, caches, packed }),
        Err(rt::Refused::NoRows) => Err(Refused::NoRows),
        Err(rt::Refused::TooLarge) => Err(Refused::TooLarge),
    }
}

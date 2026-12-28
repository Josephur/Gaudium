//! Splits the key scan of a prompt program, so that a tile leaves out keys nothing has written yet.
//!
//! A program is compiled for a context bucket, and the scan walks the whole bucket from its newest
//! keys down. Keys above the last row of a tile are masked: they cost a product and a score and select
//! nothing. The upper part of the bucket is therefore compiled several times, from different
//! tops, and the host runs the shortest of these heads that holds every key of the tile. The lower
//! part, the tail, is shared.

use super::DSA_STREAM_TILE_K;
use std::ops::Range;

/// Shorter scans stay whole: what a head leaves out there costs about as much as a second program.
pub const STREAM_SPLIT_MIN_KEYS: u32 = 131_072;
/// Heads per scan. Each one more adds command pages to every prompt program.
const HEADS: u32 = 4;
/// The least step between the tops of two heads, in stream tiles.
const MIN_STEP_TILES: u32 = 4;

/// The tiles of prompt rows a program runs for: those whose last row ends in `above + 1..=upto`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KeyReach {
    pub above: u32,
    pub upto: u32,
}

impl KeyReach {
    /// Whether to run it when the lane holds `keys` keys after the tile.
    pub fn holds(&self, keys: u64) -> bool {
        u64::from(self.above) < keys && keys <= u64::from(self.upto)
    }
}

/// The parts of one scan, as ranges of stream tiles.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamSplit {
    /// Exactly one of them runs, before the tail.
    pub heads: Vec<(Range<u32>, KeyReach)>,
    pub tail: Range<u32>,
}

impl StreamSplit {
    /// The split of a scan over `active_keys`, `None` where it stays whole.
    // TODO(rusty-bends-overhaul): for every key count in 1..=active_keys exactly one head runs, and its
    // top is not below that count.
    pub fn of(active_keys: u32) -> Option<Self> {
        if active_keys < STREAM_SPLIT_MIN_KEYS || !active_keys.is_multiple_of(DSA_STREAM_TILE_K) {
            return None;
        }
        let tiles = active_keys / DSA_STREAM_TILE_K;
        // Buckets double, so a tile in this one ends above the power of two below it.
        let floor = tiles.next_power_of_two() / 2;
        let step = (tiles - floor).div_ceil(HEADS).max(MIN_STEP_TILES);
        let mut heads = Vec::new();
        let mut above = 0;
        let mut top = floor;
        while top < tiles {
            top = (top + step).min(tiles);
            let upto = top * DSA_STREAM_TILE_K;
            heads.push((floor..top, KeyReach { above, upto }));
            above = upto;
        }
        (heads.len() > 1).then_some(Self { heads, tail: 0..floor })
    }
}

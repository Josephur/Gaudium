//! Shared paging grid, cursor packing, span partitioning and retained-value range
//! tracking for Direct-SCAL paged attention across model families (Qwen3.8, Muse Glimmer).
use super::Error;
use g2cf_exec::arena::Span;
use std::sync::OnceLock;

/// Opt-out boolean environment flag, read once: enabled unless set to `"0"`.
pub(crate) fn opt_out(cell: &'static OnceLock<bool>, name: &str) -> bool {
    *cell.get_or_init(|| std::env::var(name).map_or(true, |v| v != "0"))
}

/// Partition `span` into `count` equal contiguous slices and return slice `index`.
// TODO(rusty-bends-overhaul): index < count and count divides span.bytes() implies
// index * stride + stride <= span.bytes() with no overlap across distinct indices.
pub(crate) fn part(span: Span, count: u64, index: u64) -> Result<Span, Error> {
    if count == 0 || index >= count || !span.bytes().is_multiple_of(count) {
        return Err("invalid attention partition".into());
    }
    let stride = span.bytes() / count;
    Ok(span.subspan(index * stride, stride)?)
}

/// Fixed-page, multi-page-group KV cache grid shared by Direct-SCAL engines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PageGrid {
    /// Keys in one attention page (e.g. 4,096).
    pub(crate) page_keys: u64,
    /// Pages in one cache group (e.g. 4 -> 16,384 keys per group).
    pub(crate) pages_per_group: u64,
    /// Maximum context length in keys (a multiple of `group_keys()`).
    pub(crate) max_context: u64,
}

impl PageGrid {
    /// Keys per group (`page_keys * pages_per_group`).
    pub(crate) const fn group_keys(self) -> u64 {
        self.page_keys * self.pages_per_group
    }

    /// Total groups spanning `max_context`.
    pub(crate) const fn groups(self) -> u64 {
        self.max_context / self.group_keys()
    }

    /// Page index holding position `pos`.
    #[allow(dead_code)]
    pub(crate) const fn page_of(self, pos: u32) -> u32 {
        pos / self.page_keys as u32
    }

    /// Pages that hold at least one key visible to a tile of `t` rows starting at `pos`.
    // TODO(rusty-bends-overhaul): pos + t <= max_context implies 1 <= reach <= max_context / page_keys.
    pub(crate) fn reach(self, pos: u32, t: u32) -> Result<u64, Error> {
        let end = u64::from(pos) + u64::from(t);
        if t == 0 || end > self.max_context {
            return Err("invalid paged attention cursor".into());
        }
        Ok(end.div_ceil(self.page_keys))
    }

    /// Groups that hold at least one key visible to a tile of `t` rows starting at `pos`.
    pub(crate) fn active_groups(self, pos: u32, t: u32) -> Result<u64, Error> {
        Ok(self.reach(pos, t)?.div_ceil(self.pages_per_group))
    }

    /// Visible pages inside group `group` (`0..=pages_per_group`) for a tile ending at `end` (exclusive).
    pub(crate) const fn group_pages(self, end: u32, group: usize) -> usize {
        let reached = (end as u64).div_ceil(self.page_keys) as usize;
        let base = group * self.pages_per_group as usize;
        let cap = self.pages_per_group as usize;
        let rem = reached.saturating_sub(base);
        if rem > cap { cap } else { rem }
    }

    /// Encode relative group cursors (`pos - g * group_keys`) at word 0 of each `line_bytes`
    /// cache line in `out` for groups `0..groups`.
    pub(crate) fn write_group_cursors(
        self,
        pos: u32,
        groups: u64,
        line_bytes: usize,
        out: &mut [u8],
    ) {
        let step = self.group_keys();
        for g in 0..groups {
            let p = pos as i32 - (g * step) as i32;
            let j = g as usize * line_bytes;
            out[j..j + 4].copy_from_slice(&p.to_le_bytes());
        }
    }
}

/// Tracks which rows/pages of a retained per-layer value representation (e.g. retained FP8 V
/// or retained transposed `V^T`) are up to date for the current request, so each prompt tile
/// converts only the newly written rows or pages instead of re-converting finished history.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct RetainedTracker {
    /// Every row before this one holds its final converted value (row mode), or the tile whose
    /// page is the first one not yet complete (page mode).
    done: u32,
    /// Every page before this row has been converted whole (row mode).
    reached: u32,
}

impl RetainedTracker {
    /// Ranges two paired `tile`-row prompt tiles at `pos` convert after their KV writes.
    pub(crate) fn pair(
        &mut self,
        pos: u32,
        tile: u32,
        page_keys: u32,
        by_rows: bool,
    ) -> [(u32, u32); 2] {
        if by_rows {
            [self.rows(pos, tile, page_keys), self.rows(pos + tile, tile, page_keys)]
        } else {
            let first = self.done.min(pos) / page_keys;
            self.done = pos + tile;
            [(first, pos / page_keys), (first, (pos + tile) / page_keys)]
        }
    }

    /// Range one unpaired `tile`-row prompt tile at `pos` converts.
    pub(crate) fn single(
        &mut self,
        pos: u32,
        tile: u32,
        page_keys: u32,
        by_rows: bool,
    ) -> (u32, u32) {
        if by_rows {
            self.rows(pos, tile, page_keys)
        } else {
            let first = self.done.min(pos) / page_keys;
            self.done = pos;
            (first, pos / page_keys)
        }
    }

    fn rows(&mut self, pos: u32, tile: u32, page_keys: u32) -> (u32, u32) {
        let first = self.done.min(pos);
        let mut end = pos + tile;
        if end > self.reached {
            end = end.next_multiple_of(page_keys);
            self.reached = end;
        }
        self.done = pos + tile;
        (first, end)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grid_covers_qwen3_and_glimmer_context_ranges() {
        let q3 = PageGrid { page_keys: 4096, pages_per_group: 4, max_context: 262_144 };
        let mg = PageGrid { page_keys: 4096, pages_per_group: 4, max_context: 1_048_576 };
        assert_eq!(q3.groups(), 16);
        assert_eq!(mg.groups(), 64);
        assert_eq!(q3.reach(0, 512).unwrap(), 1);
        assert_eq!(q3.reach(4096 - 512, 512).unwrap(), 1);
        assert_eq!(q3.reach(4096, 512).unwrap(), 2);
        assert_eq!(q3.active_groups(16384 - 1, 1).unwrap(), 1);
        assert_eq!(q3.active_groups(16384, 1).unwrap(), 2);
        assert!(q3.reach(262_144, 1).is_err());
        assert_eq!(mg.active_groups(1_048_576 - 16, 16).unwrap(), 64);
        assert!(mg.reach(1_048_576 - 15, 16).is_err());
        assert_eq!(mg.group_pages(108_472 + 16, 6), 3);
        assert_eq!(mg.group_pages(108_472 + 16, 7), 0);
    }

    #[test]
    fn retained_tracker_advances_monotonically_without_reconverting_history() {
        let mut tr = RetainedTracker::default();
        assert_eq!(tr.single(0, 512, 4096, true), (0, 4096));
        assert_eq!(tr.single(512, 512, 4096, true), (512, 1024));
        assert_eq!(tr.pair(1024, 512, 4096, true), [(1024, 1536), (1536, 2048)]);
        assert_eq!(tr.pair(3584, 512, 4096, true), [(2048, 4096), (4096, 8192)]);
        // Page mode
        let mut tp = RetainedTracker::default();
        assert_eq!(tp.single(0, 512, 4096, false), (0, 0));
        assert_eq!(tp.pair(3584, 512, 4096, false), [(0, 0), (0, 1)]);
        assert_eq!(tp.single(4608, 512, 4096, false), (1, 1));
    }

    #[test]
    fn group_cursors_encode_signed_offsets() {
        let g = PageGrid { page_keys: 4096, pages_per_group: 4, max_context: 262_144 };
        let mut buf = [0u8; 3 * 128];
        g.write_group_cursors(20_000, 3, 128, &mut buf);
        let read = |i: usize| i32::from_le_bytes(buf[i * 128..i * 128 + 4].try_into().unwrap());
        assert_eq!((read(0), read(1), read(2)), (20_000, 3616, -12_768));
    }
}

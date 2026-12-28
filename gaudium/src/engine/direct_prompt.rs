//! Prompt submissions for Direct loads with one or two tile buffers. The load fixes the
//! padded width and KV capacity. Requests supply only the live row limit and media cuts.
//! The order and contents of the device programs belong to each family.

/// How a load serves a last tile whose padding would run past its allocated rows.
#[derive(Clone, Copy)]
pub(super) enum Tail {
    /// Start earlier and recompute the overlapping rows.
    Shift,
    /// Leave the remaining rows to smaller programs.
    Smaller,
}

#[derive(Clone, Copy)]
pub(super) struct Plan {
    width: usize,
    pair: Option<usize>,
    last_start: usize,
    tail: Tail,
}

/// A tile computes from `start` (possibly before the cursor) up to `end` exclusive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Tile {
    pub start: usize,
    pub end: usize,
}

impl Tile {
    pub(super) fn last_row(self) -> usize {
        self.end - self.start - 1
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Submission {
    pub first: Tile,
    pub second: Option<Tile>,
}

impl Submission {
    pub(super) fn last(self) -> Tile {
        self.second.unwrap_or(self.first)
    }

    /// Buffer and row to read, only for the submission ending this prompt.
    // TODO(rusty-bends-overhaul): the selected row is len - 1 in the last tile's coordinates.
    pub(super) fn readout(self, len: usize) -> Option<(usize, usize)> {
        (self.last().end == len).then(|| (usize::from(self.second.is_some()), self.last().last_row()))
    }
}

impl Plan {
    // TODO(rusty-bends-overhaul): a full tile fits at last_start, and a pair consumes two padded widths.
    pub(super) fn new(width: usize, capacity: usize, paired: bool, tail: Tail) -> Self {
        assert!(width > 0 && width <= capacity);
        Self { width, pair: width.checked_mul(2).filter(|_| paired), last_start: capacity - width, tail }
    }

    /// The caller has admitted the prompt. `cut` may shorten the next interval at a media
    /// boundary. `together` tests the resulting two intervals against the family's pairing rules.
    // TODO(rusty-bends-overhaul): at < end <= len for each tile, the second continues at the
    // first end, and the padded writes stay inside the allocation even at its last row.
    pub(super) fn next(
        self,
        at: usize,
        len: usize,
        limit: usize,
        cut: impl Fn(usize, usize) -> usize,
        together: impl FnOnce(Tile, Tile) -> bool,
    ) -> Option<Submission> {
        let tile = |pos: usize| {
            if pos >= len || (pos > self.last_start && matches!(self.tail, Tail::Smaller)) {
                return None;
            }
            let end = pos + (len - pos).min(self.width);
            let stop = cut(pos, end);
            (pos < stop && stop <= end).then_some(Tile { start: pos.min(self.last_start), end: stop })
        };
        if len > self.last_start + self.width || limit < self.width {
            return None;
        }
        let first = tile(at)?;
        let second = self.pair.filter(|&n| n <= limit)
            .and_then(|_| tile(first.end))
            .filter(|&second| together(first, second));
        Some(Submission { first, second })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_plan_rejects_overruns_and_cuts_without_progress() {
        let plan = Plan::new(16, 64, true, Tail::Shift);
        assert!(plan.next(48, 65, 32, |_, end| end, |_, _| true).is_none());
        assert!(plan.next(10, 53, 32, |pos, _| pos, |_, _| true).is_none());
        assert!(plan.next(10, 53, 32, |_, end| end + 1, |_, _| true).is_none());
    }

    #[test]
    fn prompt_plan_uses_the_actual_buffer_and_row_at_each_capacity_edge() {
        for width in [1, 3, 8, 17] {
            let capacity = width * 4;
            for tail in [Tail::Shift, Tail::Smaller] {
                let plan = Plan::new(width, capacity, true, tail);
                for len in 1..=capacity {
                    for at in 0..=len {
                        for limit in [0, width - 1, width, 2 * width - 1, 2 * width] {
                            let step = plan.next(at, len, limit, |_, end| end, |_, _| true);
                            let fits = |pos| matches!(tail, Tail::Shift) || pos + width <= capacity;
                            if at == len || limit < width || !fits(at) {
                                assert!(step.is_none());
                                continue;
                            }
                            let step = step.unwrap();
                            let pair = limit >= width * 2 && len > at + width && fits(at + width);
                            let start = (at + usize::from(pair) * width).min(capacity - width);
                            let end = len.min(at + if pair { width * 2 } else { width });
                            assert_eq!(step.last(), Tile { start, end });
                            assert_eq!(step.readout(len), (end == len).then(|| (usize::from(pair), len - start - 1)));
                        }
                    }
                }
            }
        }
    }
}

//! Keeps the requested residuals and sparse query alive until a prepared writing step finishes.

use super::super::direct_stage::ScratchBump;
use g2cf_exec::arena::{Span, CACHE_LINE};
use std::ops::Range;

/// Fixed at load, before any program is prepared. Observing a request only decides
/// whether to read these outputs. It never changes a program under a cache key.
#[derive(Clone, Debug, PartialEq)]
pub(in crate::engine::nemochonk::cards) struct StepReaders {
    pub hidden: Range<usize>,
    pub query: Option<usize>,
}

/// Each selected block writes its usual wide residual directly into its own slice
/// instead of alternating two addresses. The last output sent to another stage
/// already has a stable address in the transmit buffer, outside this allocation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::engine::nemochonk::cards) struct ReaderOutputs {
    pub region: Option<Span>,
    pub border: Option<(usize, Span)>,
    first: usize,
    count: usize,
    per_block: u64,
    query: Option<(usize, Span)>,
}

impl StepReaders {
    // rd_plane_extent bounds the planes and query. ScratchBump advances past
    // all of them before the planner creates the resettable work area.
    pub(super) fn reserve(
        &self,
        fixed: &mut ScratchBump,
        blocks: Range<usize>,
        tx: Option<Span>,
        per_block: u64,
        query_bytes: u64,
    ) -> Result<ReaderOutputs, String> {
        if blocks.is_empty()
            || self.hidden.start > self.hidden.end
            || (!self.hidden.is_empty() && (self.hidden.start < blocks.start || self.hidden.end > blocks.end))
            || self.query.is_some_and(|q| !blocks.contains(&q))
            || per_block == 0 || !per_block.is_multiple_of(CACHE_LINE)
            || (self.query.is_some() && (query_bytes == 0 || !query_bytes.is_multiple_of(CACHE_LINE)))
        {
            return Err("invalid writing reader layout".into());
        }
        let last = blocks.end - 1;
        let border = tx.filter(|_| self.hidden.contains(&last)).map(|out| (last, out));
        if border.is_some_and(|(_, span)| span.bytes() != per_block) {
            return Err("writing reader transmit size mismatch".into());
        }
        let count = self.hidden.len() - usize::from(border.is_some());
        let tail = if self.query.is_some() { query_bytes } else { 0 };
        let want = crate::decisions::rd_plane_extent(count as u64, per_block, tail, fixed.remaining_bytes())
            .ok_or("writing reader planes exceed fixed scratch")?;
        let bytes = want - tail;
        let region = if want > 0 { Some(fixed.alloc(want)?) } else { None };
        let query = match (region, self.query) {
            (Some(span), Some(q)) => Some((q, span.subspan(bytes, query_bytes).map_err(|e| e.to_string())?)),
            _ => None,
        };
        Ok(ReaderOutputs { region, border, first: self.hidden.start, count, per_block, query })
    }
}

impl ReaderOutputs {
    pub(super) fn hidden(&self, unit: usize) -> Result<Option<Span>, String> {
        let Some(i) = unit.checked_sub(self.first).filter(|&i| i < self.count) else {
            return Ok(None);
        };
        self.region.ok_or("missing writing output")?
            .subspan(i as u64 * self.per_block, self.per_block)
            .map(Some).map_err(|e| e.to_string())
    }

    pub(super) fn query(&self, unit: usize) -> Option<Span> {
        self.query.filter(|&(q, _)| q == unit).map(|(_, span)| span)
    }

    /// The first stream of each residual row is the hidden state seen by the readers.
    /// The sparse query follows the last local plane. Keep proposed rows unpublished
    /// until the scheduler supplies the committed prefix.
    pub(in crate::engine::nemochonk::cards) fn unpack<'a>(
        &self,
        region: &'a [u8],
        border: &[u8],
        row_bytes: usize,
        hidden_bytes: usize,
        query_unit: Option<usize>,
        mut retain: impl FnMut(usize, &[u8]),
    ) -> Result<&'a [u8], String> {
        if query_unit != self.query.map(|(unit, _)| unit)
            || region.len() as u64 != self.region.map_or(0, |sp| sp.bytes())
            || border.len() as u64 != self.border.map_or(0, |(_, sp)| sp.bytes())
            || hidden_bytes == 0 || hidden_bytes > row_bytes || !(self.per_block as usize).is_multiple_of(row_bytes)
        {
            return Err("invalid prepared observation readback".into());
        }
        let (hidden, query) = region.split_at(self.count * self.per_block as usize);
        for (i, data) in hidden.chunks_exact(self.per_block as usize).enumerate() {
            for row in data.chunks_exact(row_bytes) {
                retain(self.first + i, &row[..hidden_bytes]);
            }
        }
        if let Some((unit, _)) = self.border {
            for row in border.chunks_exact(row_bytes) {
                retain(unit, &row[..hidden_bytes]);
            }
        }
        Ok(query)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_exec::arena::Arena;

    fn backing(bytes: u64) -> Span {
        Arena::hbm(0x1001_6080_0000_0000, bytes).unwrap().backing()
    }

    #[test]
    fn step_readers_keep_only_the_first_stream_and_the_right_query() {
        let mut sc = ScratchBump::new(backing(4096));
        let _ = sc.alloc(17).unwrap();
        let tx = backing(4096).subspan(4096 - 256, 256).unwrap();
        let sel = StepReaders { hidden: 8..11, query: Some(9) };
        let out = sel.reserve(&mut sc, 8..11, Some(tx), 256, 128).unwrap();
        assert_eq!(out.region.unwrap().bytes(), 640);
        assert!(!out.region.unwrap().overlaps(tx));
        assert!(out.hidden(7).unwrap().is_none() && out.hidden(10).unwrap().is_none());
        assert!(!out.hidden(8).unwrap().unwrap().overlaps(out.hidden(9).unwrap().unwrap()));
        assert!(out.query(8).is_none());
        assert!(!out.query(9).unwrap().overlaps(out.hidden(9).unwrap().unwrap()));
        let data: Vec<u8> = (0..10).flat_map(|v| [v; 64]).collect();
        let border: Vec<u8> = (10..14).flat_map(|v| [v; 64]).collect();
        let mut seen = vec![];
        let q = out.unpack(&data, &border, 64, 16, Some(9), |layer, row| {
            assert_eq!(row.len(), 16);
            seen.push((layer, row[0]));
        }).unwrap();
        assert_eq!(seen, [(8,0),(8,1),(8,2),(8,3),(9,4),(9,5),(9,6),(9,7),(10,10),(10,11),(10,12),(10,13)]);
        assert_eq!(q, &data[512..]);
        for unit in [None, Some(8)] {
            assert!(out.unpack(&data, &border, 64, 16, unit, |_, _| panic!("partial proposal")).is_err());
        }
        for (raw, tail, stride, dim) in [
            (&data[..639], &border[..], 64, 16), (&data[..], &border[..255], 64, 16),
            (&data[..], &border[..], 0, 0), (&data[..], &border[..], 64, 65),
        ] {
            assert!(out.unpack(raw, tail, stride, dim, Some(9), |_, _| panic!("accepted invalid row")).is_err());
        }
    }

    #[test]
    fn step_readers_bound_the_selection_before_launch() {
        let sel = StepReaders { hidden: 3..4, query: None };
        let mut sc = ScratchBump::new(backing(512));
        let out = sel.reserve(&mut sc, 1..5, None, 512, 0).unwrap();
        assert_eq!(out.hidden(3).unwrap().unwrap(), out.region.unwrap());
        assert_eq!(sc.remaining_bytes(), 0);
        assert!(sel.reserve(&mut sc, 1..5, None, 128, 128).is_err());
        let mut sc = ScratchBump::new(backing(512));
        assert!(sel.reserve(&mut sc, 4..6, None, 128, 128).is_err());
        assert!(sel.reserve(&mut sc, 1..5, None, 129, 128).is_err());
        let radar = StepReaders { hidden: 0..0, query: Some(2) };
        assert!(radar.reserve(&mut sc, 4..6, None, 128, 128).is_err());
        let q = radar.reserve(&mut sc, 1..5, None, 128, 128).unwrap();
        assert_eq!(q.query(2).unwrap(), q.region.unwrap());
        assert!(q.hidden(2).unwrap().is_none());
    }
}

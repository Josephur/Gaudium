//! Clear the private state and workspace with stock compute eDMA. A read-only
//! zero tile lives in SRAM, separate from every model and observation view.
use super::{layout::Layout, reuse, Result};
use crate::engine::direct_load::{zero_copies, zero_from};
use crate::engine::shared::lease::Lease;
use g2cf_exec::{
    arena::Span,
    packets::dag::{EdmaTransfer, Node, Operation},
    runtime::dag::{DagSession, PreparedDag, ResidentBuffer},
    tpc::Element,
};

const TILE: u64 = 32 << 20;
// The long layout keeps attention probabilities in SRAM, so its zero tile
// is small and the reset runs as several programs.
pub(super) const LONG_TILE: u64 = 8 << 20;
const LINE: u64 = 128;
// Each independent eDMA copy consumes a completion. Keep the same
// margin below the strict dispatch limit as the prefix snapshots.
const INIT_WINDOW: u64 = 32 * LONG_TILE;
// Copies per reset program, below the completion depth (128 copies are
// refused; 117 were the previous single-program maximum).
const COPIES: u64 = 96;

pub(super) struct Reset {
    programs: Vec<PreparedDag>,
    zeros: ResidentBuffer,
}

// TODO(rusty-bends-overhaul): split only at cache lines, without gaps.
// No byte of the constant prefix or of another owner's slab may be touched.
fn ranges(bytes: u64, first: u64, tile: u64) -> Result<Vec<(u64, u64)>> {
    if !matches!(tile, TILE | LONG_TILE) {
        return Err("unknown reset tile".into());
    }
    if first == 0 || first >= bytes || !first.is_multiple_of(LINE) || !bytes.is_multiple_of(LINE) {
        return Err("invalid Direct reset extent".into());
    }
    let count = (bytes - first).div_ceil(tile);
    if count > COPIES {
        return Err("Direct reset program exceeds its window".into());
    }
    let mut spans = Vec::with_capacity(count as usize);
    let mut off = first;
    while off < bytes {
        let n = tile.min(bytes - off);
        spans.push((off, n));
        off += n;
    }
    Ok(spans)
}

// TODO(rusty-bends-overhaul): exclude just the terminal backup and
// alignment padding here. Reset separately excludes the masked KV
// prefix and the fully overwritten attention workspace.
pub(super) fn reset_end(layout: &Layout, capacity: u64) -> Result<u64> {
    if layout.bytes != capacity {
        return Err("reset slab size changed".into());
    }
    match layout.fields.get(reuse::BACKUP) {
        Some(f)
            if f.offset >= layout.state_end
                && f.bytes == reuse::size(layout)?
                && f.offset
                    .checked_add(f.bytes)
                    .and_then(|x| x.checked_next_multiple_of(4096))
                    == Some(capacity) =>
        {
            Ok(f.offset)
        }
        Some(_) => Err("invalid prefix backup range".into()),
        None => Ok(capacity),
    }
}

impl Reset {
    pub(super) fn build(
        s: &mut DagSession,
        slab: ResidentBuffer,
        layout: &Layout,
        lease: &Lease,
    ) -> Result<Self> {
        let bytes = reset_end(layout, slab.bytes())?;
        let first = layout
            .weight_bytes
            .checked_add(layout.pinned_kv)
            .ok_or("Direct KV overflow")?;
        let mutable_end = layout.fields.get("#attention").map_or(bytes, |f| f.offset);
        if mutable_end > bytes || mutable_end < layout.state_end {
            return Err("invalid Direct reset range".into());
        }
        let tile = if layout.long() { LONG_TILE } else { TILE };
        let zero = s.alloc_sram(tile)?;
        s.upload(zero, &vec![0; tile as usize])?;
        // Initialise future KV rows once. Every later request rewrites
        // its valid rows and masks the suffix before any normalization.
        let mut lo = layout.weight_bytes;
        while lo < first {
            lease.before_program()?;
            let hi = first.min(lo + INIT_WINDOW);
            let init = Self::prepare(s, slab, zero, ranges(hi, lo, tile)?)
                .map_err(|e| format!("Direct KV initialization [{lo},{hi}): {e}"))?;
            s.run(&init)?;
            s.release(init)?;
            lo = hi;
        }
        if first >= mutable_end {
            return Err("invalid Direct reset extent".into());
        }
        let mut programs = vec![];
        let mut lo = first;
        while lo < mutable_end {
            let hi = mutable_end.min(lo + COPIES * tile);
            let program = Self::prepare(s, slab, zero, ranges(hi, lo, tile)?)
                .map_err(|e| format!("Direct mutable reset [{lo},{hi}): {e}"))?;
            programs.push(program);
            lo = hi;
        }
        Ok(Self {
            programs,
            zeros: zero,
        })
    }

    fn prepare(
        s: &mut DagSession,
        slab: ResidentBuffer,
        zero: ResidentBuffer,
        spans: Vec<(u64, u64)>,
    ) -> Result<PreparedDag> {
        let mut nodes = Vec::with_capacity(spans.len());
        for (off, n) in spans {
            let src = zero.span().subspan(0, n)?;
            let dst = slab.span().subspan(off, n)?;
            let copy = EdmaTransfer::linear(src, dst, n.try_into()?, Element::Bf16)?;
            nodes.push(Node {
                op: Operation::Edma(copy),
                after: vec![],
            });
        }
        let program = s.prepare(|_| Ok(nodes))?;
        s.verify_program(&program)?;
        Ok(program)
    }

    /// Zeroes `spans` beside the load, once: caches that are read whole must hold finite rows behind a
    /// cursor too, whose values still meet a zero weight (`0 * NaN`).
    pub(super) fn zero(&self, s: &mut DagSession, spans: impl IntoIterator<Item = Span>) -> Result<()> {
        Ok(zero_from(s, self.zeros.span(), spans).map_err(|e| format!("zero the lanes' memory: {e}"))?)
    }

    /// Programs that zero `spans`, to run at any time.
    pub(super) fn of(&self, s: &mut DagSession, spans: impl IntoIterator<Item = Span>) -> Result<Vec<PreparedDag>> {
        zero_copies(self.zeros.span(), spans)?.into_iter().map(|nodes| {
            let program = s.prepare(|_| Ok(nodes))?;
            s.verify_program(&program)?;
            Ok(program)
        }).collect()
    }

    /// Command pages of [`Self::of`], more than it takes.
    pub(super) fn pages(spans: impl IntoIterator<Item = Span>) -> usize {
        4 + spans.into_iter().map(|s| s.bytes().div_ceil(LONG_TILE) as usize).sum::<usize>().div_ceil(2)
    }

    pub(super) fn run(&self, s: &mut DagSession, lease: &Lease) -> Result<()> {
        for program in &self.programs {
            lease.before_program()?;
            s.run(program)?;
        }
        Ok(())
    }
    pub(super) fn verify(&self, s: &mut DagSession) -> Result<()> {
        for program in &self.programs {
            s.verify_program(program)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn full_context_kv_is_cleared_in_bounded_submissions() {
        let first = 54u64 << 30;
        let end = first + (16 << 30);
        let mut cursor = first;
        while cursor < end {
            let next = end.min(cursor + INIT_WINDOW);
            let spans = ranges(next, cursor, LONG_TILE).unwrap();
            assert!(spans.len() <= 32);
            for (offset, bytes) in spans {
                assert_eq!(offset, cursor);
                cursor += bytes;
            }
        }
        assert_eq!(cursor, end);
    }
    #[test]
    fn exact_coverage_and_rejections() {
        for prefix in [LINE, TILE, TILE * 1000 + LINE] {
            for n in [
                LINE,
                TILE - LINE,
                TILE,
                TILE + LINE,
                58 * TILE - LINE,
                COPIES * TILE,
            ] {
                let spans = ranges(prefix + n, prefix, TILE).unwrap();
                assert_eq!(spans.len() as u64, n.div_ceil(TILE));
                let mut offset = prefix;
                for (start, len) in spans {
                    assert_eq!(offset, start);
                    assert!(len > 0 && len <= TILE && len.is_multiple_of(LINE));
                    offset += len;
                }
                assert_eq!(offset, prefix + n);
            }
        }
        for (bytes, first) in [
            (0, 0),
            (LINE, 0),
            (LINE, LINE),
            (TILE, 1),
            (TILE + 1, LINE),
            ((COPIES + 1) * TILE, LINE),
            (u64::MAX, LINE),
        ] {
            assert!(ranges(bytes, first, TILE).is_err());
        }
    }
}

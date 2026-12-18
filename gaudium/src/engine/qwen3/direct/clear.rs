//! Clear the private state and workspace with stock compute eDMA. A read-only
//! zero tile lives in SRAM, separate from every model and observation view.
use super::{layout::Layout, snapshot, Result};
use g2cf_exec::{
    packets::dag::{EdmaTransfer, Node, Operation},
    runtime::dag::{DagSession, PreparedDag, ResidentBuffer},
    tpc::Element,
};

const TILE: u64 = 32 << 20;
const LINE: u64 = 128;

pub(super) struct Reset {
    program: PreparedDag,
    _zero: ResidentBuffer,
}

// TODO(rusty-bends-overhaul): split only at cache lines, without gaps.
// No byte of the constant prefix or of another owner's slab may be touched.
fn chunks(bytes: u64, first: u64) -> Result<Vec<(u64, u64)>> {
    if first == 0 || first >= bytes || !first.is_multiple_of(LINE) || !bytes.is_multiple_of(LINE) {
        return Err("invalid Direct reset extent".into());
    }
    let count = (bytes - first).div_ceil(TILE);
    if count > 128 {
        return Err("Direct reset program exceeds its window".into());
    }
    let mut spans = Vec::with_capacity(count as usize);
    let mut off = first;
    while off < bytes {
        let n = TILE.min(bytes - off);
        spans.push((off, n));
        off += n;
    }
    Ok(spans)
}

// TODO(rusty-bends-overhaul): only an exact terminal backup and page
// padding may survive a request outside the read-only weight span.
pub(super) fn reset_end(layout: &Layout, capacity: u64) -> Result<u64> {
    if layout.bytes != capacity {
        return Err("reset slab size changed".into());
    }
    match layout.fields.get(snapshot::BACKUP) {
        Some(f)
            if f.offset >= layout.state_end
                && f.bytes == snapshot::size(layout)?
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
    pub(super) fn build(s: &mut DagSession, slab: ResidentBuffer, layout: &Layout) -> Result<Self> {
        let bytes = reset_end(layout, slab.bytes())?;
        let spans = chunks(bytes, layout.weight_bytes)?;
        let zero = s.alloc_sram(TILE)?;
        s.upload(zero, &vec![0; TILE as usize])?;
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
        Ok(Self {
            program,
            _zero: zero,
        })
    }

    pub(super) fn run(&self, s: &mut DagSession) -> Result<()> {
        s.run(&self.program)?;
        Ok(())
    }
    pub(super) fn verify(&self, s: &mut DagSession) -> Result<()> {
        s.verify_program(&self.program)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_coverage_and_rejections() {
        for prefix in [LINE, TILE, TILE * 1000 + LINE] {
            for n in [
                LINE,
                TILE - LINE,
                TILE,
                TILE + LINE,
                58 * TILE - LINE,
                128 * TILE,
            ] {
                let spans = chunks(prefix + n, prefix).unwrap();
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
            (129 * TILE, LINE),
            (u64::MAX, LINE),
        ] {
            assert!(chunks(bytes, first).is_err());
        }
    }
}

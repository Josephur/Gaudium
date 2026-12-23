//! Device addresses for a lowered graph: the persistent buffers by name, the graph's own
//! intermediates packed into one scratch area by lifetime, and from those the bytes each operation
//! reads and writes (its DAG edges) and its TPC tensors.

use super::lower::{Lowered, Op, Operand, Work};
use crate::engine::direct_order::{predecessors, Access};
use g2cf_exec::{
    arena::{Span, CACHE_LINE},
    tpc::Tensor,
};
use std::collections::BTreeMap;

/// Buffers start on this boundary (a cache line, the TPC and MME view alignment).
pub(crate) const ALIGN: u64 = CACHE_LINE;

/// `n` bytes in whole cache lines (a buffer is allocated, counted and cleared by whole lines).
// TODO(rusty-bends-overhaul): up(n) = Ok(l) => l >= n, l % ALIGN == 0, l - n < ALIGN.
pub(crate) fn up(n: u64) -> Result<u64, String> {
    n.checked_next_multiple_of(ALIGN).ok_or_else(|| "buffer size overflows".to_string())
}

/// Whether intermediates whose lifetimes do not meet may share bytes. The DAG constructor admits a
/// rewrite of bytes an earlier operation touched only when every earlier view lies inside the new
/// write, which lifetime packing of differently sized buffers does not guarantee: each
/// intermediate keeps its own bytes until the packing places only such rewrites.
pub(crate) const SHARE_SCRATCH: bool = false;

/// Offsets of the intermediates of `l` inside one scratch area, and its size. With `share`, two
/// intermediates share bytes only if no operation that touches one runs between the first and
/// last operation that touch the other: the hazard edges then order the second after the first's
/// last reader.
// TODO(rusty-bends-overhaul): two intermediates whose operation intervals intersect (any two
// without `share`) get disjoint byte ranges, and every range lies inside the returned size.
pub(crate) fn scratch_with(l: &Lowered, share: bool) -> Result<(Vec<Option<u64>>, u64), String> {
    let mut life: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
    for (i, op) in l.ops.iter().enumerate() {
        for v in op.inputs.iter().chain(&op.outputs) {
            if !l.buffers[v.buffer].persistent {
                let e = life.entry(v.buffer).or_insert((i, i));
                e.1 = i;
            }
        }
    }
    let mut order: Vec<usize> = life.keys().copied().collect();
    // What a shared run touches comes first, in the run's own order: its addresses depend on
    // nothing else of the graph.
    let first = super::share::placement(l);
    order.sort_by_key(|&b| {
        let run = first.iter().position(|&x| x == b);
        (run.is_none(), run, std::cmp::Reverse(l.buffers[b].bytes), b)
    });
    let mut placed: Vec<(u64, u64, usize, usize)> = Vec::new();
    let mut offsets = vec![None; l.buffers.len()];
    let mut total = 0u64;
    for b in order {
        let size = up(l.buffers[b].bytes.max(1))?;
        let (first, last) = life[&b];
        let mut busy: Vec<(u64, u64)> = placed
            .iter()
            .filter(|&&(_, _, f, z)| !share || (f <= last && first <= z))
            .map(|&(o, s, _, _)| (o, o + s))
            .collect();
        busy.sort_unstable();
        let mut at = 0u64;
        for (lo, hi) in busy {
            if at + size <= lo {
                break;
            }
            at = at.max(hi);
        }
        placed.push((at, size, first, last));
        offsets[b] = Some(at);
        total = total.max(at.checked_add(size).ok_or("scratch overflows")?);
    }
    Ok((offsets, total))
}

/// [`scratch_with`] as the runtime places intermediates ([`SHARE_SCRATCH`]).
pub(crate) fn scratch(l: &Lowered) -> Result<(Vec<Option<u64>>, u64), String> {
    scratch_with(l, SHARE_SCRATCH)
}

/// The span of every buffer of `l`: a persistent one from `persistent` by name (at least as large
/// as the graph's buffer), an intermediate inside `area` at its [`scratch`] offset.
pub(crate) fn spans(l: &Lowered, persistent: &BTreeMap<String, Span>, area: Span) -> Result<Vec<Span>, String> {
    let (offsets, total) = scratch(l)?;
    if total > area.bytes() {
        return Err(format!("scratch needs {total} bytes, the area has {}", area.bytes()));
    }
    l.buffers
        .iter()
        .zip(offsets)
        .map(|(b, off)| match off {
            Some(o) => area.subspan(o, b.bytes).map_err(|e| e.to_string()),
            None => {
                let s = persistent.get(&b.name).ok_or_else(|| format!("no buffer for {}", b.name))?;
                if s.bytes() < b.bytes || !s.address().is_multiple_of(ALIGN) {
                    return Err(format!("buffer for {} too small or misaligned", b.name));
                }
                Ok(*s)
            }
        })
        .collect()
}

/// The bytes of one operand.
pub(crate) fn view(spans: &[Span], v: &Operand) -> Result<Span, String> {
    spans[v.buffer].subspan(0, v.bytes).map_err(|e| e.to_string())
}

/// What each operation reads and writes.
pub(crate) fn accesses(l: &Lowered, spans: &[Span]) -> Result<Vec<Access>, String> {
    let range = |v: &Operand| view(spans, v).map(|s| s.address()..s.address() + s.bytes());
    l.ops
        .iter()
        .map(|op| {
            Ok(Access {
                reads: op.inputs.iter().map(range).collect::<Result<_, String>>()?,
                writes: op.outputs.iter().map(range).collect::<Result<_, String>>()?,
            })
        })
        .collect()
}

/// The direct predecessors of every operation.
pub(crate) fn edges(l: &Lowered, spans: &[Span]) -> Result<Vec<Vec<usize>>, String> {
    predecessors(&accesses(l, spans)?, &l.control)
}

/// The TPC tensors of a TPC operation, inputs first.
pub(crate) fn tensors(op: &Op, spans: &[Span]) -> Result<Vec<Tensor>, String> {
    debug_assert!(matches!(op.work, Work::Tpc(_)));
    op.inputs
        .iter()
        .chain(&op.outputs)
        .map(|v| {
            let dims = v
                .dims
                .iter()
                .map(|&d| u32::try_from(d).map_err(|_| format!("{}: dim {d} exceeds 32 bits", op.node)))
                .collect::<Result<Vec<u32>, String>>()?;
            Tensor::dense(view(spans, v)?, &dims).map_err(|e| format!("{}: {e}", op.node))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::lower::{Buffer, Lowered, Op, Operand, Work};
    use super::*;

    fn op(ins: &[usize], outs: &[usize]) -> Op {
        let v = |&b: &usize| Operand { buffer: b, dims: vec![64], bytes: 128, dtype: crate::synapse::ffi::SynDataType::Bf16 };
        Op {
            node: String::new(),
            work: Work::Matrix(super::super::lower::Matrix {
                m: 1,
                k: 64,
                n: 64,
                batches: 1,
                b: g2cf_mme_desc::BLayout::Kn,
                f32_out: false,
                slices: 1,
                blocks: 1,
            }),
            inputs: ins.iter().map(v).collect(),
            outputs: outs.iter().map(v).collect(),
        }
    }

    #[test]
    fn scratch_reuses_only_dead_buffers() {
        let buf = |n: &str, bytes, persistent| Buffer { name: n.into(), bytes, persistent };
        let l = Lowered {
            buffers: vec![buf("x", 128, true), buf("a", 300, false), buf("b", 128, false), buf("c", 100, false)],
            ops: vec![op(&[0], &[1]), op(&[1], &[2]), op(&[2], &[3]), op(&[3], &[0])],
            ..Default::default()
        };
        let (_, total) = scratch_with(&l, false).unwrap();
        assert_eq!(total, 384 + 128 + 128);
        let (off, total) = scratch_with(&l, true).unwrap();
        assert_eq!(off[0], None);
        // a lives over ops 0..=1, b over 1..=2, c over 2..=3: a and c may share, b may not.
        let (a, b, c) = (off[1].unwrap(), off[2].unwrap(), off[3].unwrap());
        assert!(a + 384 <= b || b + 128 <= a);
        assert!(b + 128 <= c || c + 128 <= b);
        assert_eq!(total, 384 + 128);
        assert!(off.iter().flatten().all(|o| o % ALIGN == 0));
    }
}

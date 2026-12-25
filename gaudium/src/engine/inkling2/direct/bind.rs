//! Device addresses for a lowered graph: the persistent buffers by name, the graph's own
//! intermediates packed into one scratch area by lifetime, and from those the bytes each operation
//! reads and writes (its DAG edges) and its TPC tensors.

use super::lower::{Lowered, Op, Operand, Work};
use super::program::{self, Life};
use crate::engine::direct_abi::{self, HALVES};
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

/// Offsets of the intermediates of `l` inside one scratch area, and its size, by the programs that touch
/// each.
// TODO(rusty-bends-overhaul): two intermediates that live in one program at the same time, or on both sides
// of one, get disjoint byte ranges, and every range lies inside the returned size.
fn packed(l: &Lowered, lives: &[Option<Life>]) -> Result<(Vec<Option<u64>>, u64), String> {
    let meet = |a: &Life, b: &Life| a.iter().zip(b).any(|(a, b)| a.0 <= b.1 && b.0 <= a.1);
    let mut order: Vec<(usize, Life)> = lives.iter().enumerate().filter_map(|(b, life)| Some((b, (*life)?))).collect();
    order.sort_by_key(|&(b, _)| (std::cmp::Reverse(l.buffers[b].bytes), b));
    let mut placed: Vec<(u64, u64, Life)> = Vec::new();
    let mut offsets = vec![None; l.buffers.len()];
    let mut total = 0u64;
    for (b, life) in order {
        let size = up(l.buffers[b].bytes.max(1))?;
        let mut busy: Vec<(u64, u64)> = placed
            .iter()
            .filter(|(_, _, other)| meet(&life, other))
            .map(|&(o, s, _)| (o, o + s))
            .collect();
        busy.sort_unstable();
        let mut at = 0u64;
        for (lo, hi) in busy {
            if at + size <= lo {
                break;
            }
            at = at.max(hi);
        }
        placed.push((at, size, life));
        offsets[b] = Some(at);
        total = total.max(at.checked_add(size).ok_or("scratch overflows")?);
    }
    Ok((offsets, total))
}

/// Where the intermediates of `l` lie. The DAG constructor admits a rewrite of bytes an earlier operation of
/// the program touched only when every earlier view lies inside the new write, which buffers of different
/// sizes do not guarantee: only intermediates no program has both of share bytes. A program begins when the
/// one before it is done.
pub(crate) fn scratch(l: &Lowered) -> Result<(Vec<Option<u64>>, u64), String> {
    stored_first(l)?;
    packed(l, &program::lives(l)?)
}

/// Refuses a graph that reads bytes of an intermediate no operation before stored: what the host or another
/// graph writes has to be persistent, or the read finds whatever the scratch held.
// TODO(rusty-bends-overhaul): every byte an operation reads of an intermediate was written by an earlier one.
fn stored_first(l: &Lowered) -> Result<(), String> {
    let mut stored: BTreeMap<usize, Vec<(u64, u64)>> = BTreeMap::new();
    for op in &l.ops {
        for v in op.inputs.iter().filter(|v| !l.buffers[v.buffer].persistent) {
            let (mut at, end) = (v.offset, v.offset + v.bytes);
            for &(lo, hi) in stored.get(&v.buffer).into_iter().flatten() {
                if lo <= at {
                    at = at.max(hi);
                }
            }
            if at < end {
                return Err(format!("{} reads byte {at} of {}, which nothing stored", op.node, l.buffers[v.buffer].name));
            }
        }
        for v in op.outputs.iter().filter(|v| !l.buffers[v.buffer].persistent) {
            let parts = stored.entry(v.buffer).or_default();
            parts.push((v.offset, v.offset + v.bytes));
            parts.sort_unstable();
        }
    }
    Ok(())
}

/// The span of every buffer of `l`: a persistent one from `persistent` by name (at least as large
/// as the graph's buffer), an intermediate inside `area` at its [`scratch`] offset. An intermediate with
/// the name of one of `persistent` is refused: whoever reads that buffer would find an older step's.
// TODO(rusty-bends-overhaul): what a graph writes of a tensor the load has a buffer of lies in that buffer.
pub(crate) fn spans(l: &Lowered, persistent: &BTreeMap<String, Span>, area: Span) -> Result<Vec<Span>, String> {
    let (offsets, total) = scratch(l)?;
    if total > area.bytes() {
        return Err(format!("scratch needs {total} bytes, the area has {}", area.bytes()));
    }
    l.buffers
        .iter()
        .zip(offsets)
        .map(|(b, off)| match off {
            Some(_) if persistent.contains_key(&b.name) => Err(format!("{} has a buffer and is scratch here", b.name)),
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
    spans[v.buffer].subspan(v.offset, v.bytes).map_err(|e| e.to_string())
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

/// The TPC tensors of a TPC or steering operation, inputs first.
pub(crate) fn tensors(op: &Op, spans: &[Span]) -> Result<Vec<Tensor>, String> {
    debug_assert!(matches!(op.work, Work::Tpc(_) | Work::Steer { .. }));
    op.inputs
        .iter()
        .chain(&op.outputs)
        .map(|v| {
            let dims = v
                .dims
                .iter()
                .map(|&d| u32::try_from(d).map_err(|_| format!("{}: dim {d} exceeds 32 bits", op.node)))
                .collect::<Result<Vec<u32>, String>>()?;
            let (el, span) = (super::kernels::element(v.dtype)?, view(spans, v)?);
            if dims.contains(&HALVES) {
                return direct_abi::tensor(&dims, el, span).ok_or_else(|| format!("{}: parts {dims:?} of {} bytes", op.node, v.bytes));
            }
            Tensor::dense(span, &dims).map_err(|e| format!("{}: {e}", op.node))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::lower::{Buffer, Lowered, Op, Operand, Work};
    use super::*;

    fn op(ins: &[usize], outs: &[usize]) -> Op {
        let v = |&b: &usize| Operand { buffer: b, offset: 0, dims: vec![64], bytes: 128, dtype: crate::synapse::ffi::SynDataType::Bf16 };
        Op {
            node: String::new(),
            work: Work::Matrix(super::super::lower::Matrix {
                m: 1,
                k: 64,
                n: 64,
                batches: 1,
                a_batches: 1,
                b: g2cf_mme_desc::BLayout::Kn,
                f32_out: false,
                slices: 1,
            }),
            inputs: ins.iter().map(v).collect(),
            outputs: outs.iter().map(v).collect(),
        }
    }

    /// The position of the second half of a tile was such a buffer once.
    #[test]
    fn an_intermediate_nothing_stored_is_refused() {
        let buf = |n: &str, bytes, persistent| Buffer { name: n.into(), bytes, persistent };
        let with = |ops, persistent| Lowered { buffers: vec![buf("x", 128, true), buf("a", 256, persistent)], ops, ..Default::default() };
        let part = |mut op: Op, offset| {
            op.inputs.iter_mut().chain(&mut op.outputs).filter(|v| v.buffer == 1).for_each(|v| v.offset = offset);
            op
        };
        let (store, read) = (|at| part(op(&[0], &[1]), at), |at| part(op(&[1], &[0]), at));
        assert!(stored_first(&with(vec![store(128), store(0), read(128), read(0)], false)).is_ok());
        for ops in [vec![read(0)], vec![read(0), store(0)], vec![store(0), read(128)], vec![store(0), read(64)]] {
            assert!(stored_first(&with(ops.clone(), false)).is_err());
            assert!(scratch(&with(ops.clone(), false)).is_err());
            assert!(stored_first(&with(ops, true)).is_ok());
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
        let life = |first, last| Some([(first, last), (first, last)]);
        let (_, total) = packed(&l, &[None, life(0, 1), life(1, 2), Some([(2, 3), (1, 3)])]).unwrap();
        assert_eq!(total, 384 + 128 + 128, "the other way to cut has a and c in one program");
        let (off, total) = packed(&l, &[None, life(0, 1), life(1, 2), life(2, 3)]).unwrap();
        assert_eq!(off[0], None);
        // a lives over ops 0..=1, b over 1..=2, c over 2..=3: a and c may share, b may not.
        let (a, b, c) = (off[1].unwrap(), off[2].unwrap(), off[3].unwrap());
        assert!(a + 384 <= b || b + 128 <= a);
        assert!(b + 128 <= c || c + 128 <= b);
        assert_eq!(total, 384 + 128);
        assert!(off.iter().flatten().all(|o| o % ALIGN == 0));
    }
}

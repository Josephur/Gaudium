//! Consecutive attention waves share the ping-pong buffers. Their FP32
//! per-token products need distinct destinations: the next wave cannot
//! overwrite one row of an earlier multi-row softmax or output read.
use super::*;
use g2cf_mme_desc::{Bf16Matrix, Fp32Gemm, Fp32Matrix, Input};
use std::{cell::RefCell, collections::VecDeque};

struct Consumer {
    pin: Pinned,
    tensors: Vec<Tensor>,
    scalars: Vec<u32>,
    original: Launch,
}

struct Record<'a>(&'a dyn PinnedLauncher, RefCell<VecDeque<Consumer>>);

impl KernelLauncher for Record<'_> {
    fn launch(&self, k: K, v: &[(Span, &[u32])], s: &[u32], i: IndexSpace) -> Result<Launch, String> {
        self.0.launch(k, v, s, i)
    }
}

impl PinnedLauncher for Record<'_> {
    fn launch_pinned(&self, p: &Pinned, t: &[Tensor], s: &[u32]) -> Result<Launch, String> {
        let original = self.0.launch_pinned(p, t, s)?;
        if matches!(p.file, "dsa_softmax_gaudi2.o" | "dsa_out_gaudi2.o") {
            self.1.borrow_mut().push_back(Consumer {
                pin: *p,
                tensors: t.to_vec(),
                scalars: s.to_vec(),
                original: original.clone(),
            });
        }
        Ok(original)
    }
}

// TODO(rusty-bends-overhaul): relocate complete contiguous FP32 outputs and their sole reader together, within the unused end of block work.
fn relocate(
    launcher: &dyn PinnedLauncher,
    reads: &mut VecDeque<Consumer>,
    nodes: &mut [Node],
    work: Span,
    offset: u64,
) -> Result<(), String> {
    let mut i = 0;
    while i < nodes.len() {
        if !matches!(nodes[i].op, Operation::Fp32(_)) {
            i += 1;
            continue;
        }
        let mut read = reads.pop_front().ok_or("missing attention reader")?;
        let first = read.tensors.first_mut().ok_or("missing attention input")?;
        let src = first.buffer;
        let at = src
            .address()
            .checked_sub(work.address())
            .and_then(|v| v.checked_add(offset))
            .ok_or("attention offset")?;
        let dst = work.subspan(at, src.bytes()).map_err(|e| e.to_string())?;
        let mut written = 0;
        while let Some(Node {
            op: Operation::Fp32(g), ..
        }) = nodes.get_mut(i)
        {
            let [a, b, c] = g.matrix_spans();
            let [m, k, n] = g.dimensions();
            let [sa, sb, sc] = g.row_strides();
            if g.input() != Input::Bf16
                || c.0 != src.address() + written
                || sc != n
                || c.1 != 4 * u64::from(m) * u64::from(n)
            {
                return Err("non-contiguous attention product".into());
            }
            let output = dst.subspan(written, c.1).map_err(|e| e.to_string())?;
            let moved = Fp32Gemm::new(
                m,
                k,
                n,
                g.b_layout(),
                Bf16Matrix::new(a.0, a.1, sa),
                Bf16Matrix::new(b.0, b.1, sb),
                Fp32Matrix::new(output.address(), c.1, sc),
            )
            .map_err(|e| e.to_string())?;
            if moved.tile_shape() != g.tile_shape() {
                return Err("attention geometry changed".into());
            }
            *g = moved;
            written += c.1;
            i += 1;
        }
        let Some(Node {
            op: Operation::Tpc(t), ..
        }) = nodes.get_mut(i)
        else {
            return Err("missing attention consumer".into());
        };
        if written != src.bytes() || read.original.program() != t.program() || read.original.context() != t.context() {
            return Err("attention reader changed".into());
        }
        if offset != 0 {
            first.buffer = dst;
            *t = launcher.launch_pinned(&read.pin, &read.tensors, &read.scalars)?;
        }
        i += 1;
    }
    Ok(())
}

pub(super) fn eligible(rows: u32) -> bool {
    matches!(rows, 2048 | 4096)
}

// TODO(rusty-bends-overhaul): never cross a conditional, DMA or block boundary. Every root of a later wave waits for all earlier sinks.
pub(in crate::engine::nemochonk::cards::lossless) fn build(
    l: &dyn PinnedLauncher,
    rows: u32,
    plan: impl FnOnce(&dyn PinnedLauncher) -> Result<PlannedStagePrefill, String>,
) -> Result<PlannedStagePrefill, String> {
    if !eligible(rows) {
        return plan(l);
    }
    let recorder = Record(l, RefCell::default());
    let mut plan = plan(&recorder)?;
    let mut reads = recorder.1.into_inner();
    let mut out: Vec<PlannedPrefillDag> = Vec::new();
    let mut waves = 0;
    let mut previous = None;
    for mut d in plan.dags {
        if !matches!(d.kind, PrefillDagKind::AttentionWave) {
            waves = 0;
            out.push(d);
            continue;
        }
        let mut lo = u64::MAX;
        let mut hi = 0;
        for node in &d.nodes {
            if let Operation::Fp32(g) = &node.op {
                let (a, len) = g.matrix_spans()[2];
                lo = lo.min(a);
                hi = hi.max(a.checked_add(len).ok_or("attention end")?);
            }
        }
        let range = (lo, hi);
        if d.reach.is_some() || previous != Some(range) {
            waves = 0;
        }
        previous = Some(range);
        let offset = wave_offset(plan.block_work, range, waves)?;
        if offset == 0 {
            waves = 0;
        }
        relocate(l, &mut reads, &mut d.nodes, plan.block_work, offset)?;
        if waves == 0 {
            waves = u64::from(d.reach.is_none());
            out.push(d);
            continue;
        }
        let prev = out.last_mut().ok_or("missing previous wave")?;
        let offset = prev.nodes.len();
        let mut sink = vec![true; offset];
        for (i, node) in prev.nodes.iter().enumerate() {
            for &dep in &node.after {
                if dep >= i {
                    return Err("unordered prefill wave".into());
                }
                sink[dep] = false;
            }
        }
        let sinks: Vec<_> = (0..offset).filter(|&i| sink[i]).collect();
        for node in &mut d.nodes {
            if node.after.is_empty() {
                node.after.extend_from_slice(&sinks);
            } else {
                for dep in &mut node.after {
                    *dep += offset;
                }
            }
        }
        prev.nodes.append(&mut d.nodes);
        if prev.nodes.len() > super::super::super::decode_stage_join::MAX_JOINED_STAGE_NODES {
            return Err("attention chain too long".into());
        }
        for span in d.reuse {
            if !prev.reuse.contains(&span) {
                prev.reuse.push(span);
            }
        }
        waves += 1;
    }
    if !reads.is_empty() {
        return Err("extra attention reader".into());
    }
    plan.dags = out;
    Ok(plan)
}

// Groups of up to four for an extended tile. Leave room for the projection
// unpacks and joins that follow this pass. Shorter groups reuse the same slab.
// TODO(rusty-bends-overhaul): restart the group before any relocated byte passes the block boundary.
fn wave_offset(work: Span, (lo, hi): (u64, u64), waves: u64) -> Result<u64, String> {
    let start = lo.checked_sub(work.address()).ok_or("attention below block")?;
    let len = hi
        .checked_sub(lo)
        .filter(|&n| n > 0)
        .ok_or("missing attention products")?;
    work.subspan(start, len).map_err(|e| e.to_string())?;
    Ok(len
        .checked_mul(waves)
        .filter(|&off| waves < 4 && off <= work.bytes() - start - len)
        .unwrap_or(0))
}

#[test]
fn wave_slices_do_not_wrap_or_escape_the_block() {
    let work = g2cf_exec::arena::Arena::hbm(0x1001_6008_0000_0000, 4096)
        .unwrap()
        .backing();
    let base = work.address();
    assert!([2048, 4096].into_iter().all(eligible));
    assert!([1024, 2049, 3072, 4097].into_iter().all(|rows| !eligible(rows)));
    let offsets = |end| {
        (0..=4)
            .map(|i| wave_offset(work, (base + 1024, base + end), i).unwrap())
            .collect::<Vec<_>>()
    };
    assert_eq!(offsets(1792), [0, 768, 1536, 2304, 0]);
    assert_eq!(offsets(2048), [0, 1024, 2048, 0, 0]);
    assert!(wave_offset(work, (base - 1, base), 0).is_err());
    assert!(wave_offset(work, (base, base + 4097), 0).is_err());
    assert!(wave_offset(work, (base, base), 0).is_err());
    assert!(wave_offset(work, (base, 0), 0).is_err());
}

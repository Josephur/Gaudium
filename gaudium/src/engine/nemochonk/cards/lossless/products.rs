//! The products of prompt tiles and of the output head with compressed weights.
//!
//! Standalone readouts and prefill panels. Short writing steps share the banks in inline.rs.
use super::super::decode_cache::{JoinedNodeGroup, PinnedLauncher};
use super::super::stage_loader::MtpWeightSpans;
use super::*;
use crate::engine::direct_abi::Pinned;
use g2cf_exec::{
    packets::dag::{Node, Operation},
    tpc::{IndexSpace, Tensor},
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Input};

fn sub(s: Span, start: u64, len: u64) -> Result<Span, String> {
    s.subspan(start, len).map_err(|e| format!("LBF16 span: {e}"))
}

fn unpack(space: IndexSpace) -> Pinned {
    Pinned {
        file: LBF16_4E_KERNEL_FILE,
        spec: LBF16_4E_SPEC,
        scalars: &[],
        space,
    }
}

impl Packed {
    fn matrix(&self, s: Span) -> Result<&Lbf16UploadedMatrix, String> {
        self.matrices
            .get(&s.address())
            .ok_or_else(|| "unregistered LBF16 projection".into())
    }

    pub(in crate::engine::nemochonk::cards) fn head_product(
        &self,
        launcher: &dyn PinnedLauncher,
        weight: Span,
        a: Span,
        c: Span,
        rows: u32,
        fp32: bool,
        block: Option<u32>,
    ) -> Result<Vec<Node>, String> {
        let w = self.matrix(weight)?;
        if !fp32 {
            return self.bf16(launcher, w, a, c, rows);
        }
        let (n, k) = (w.rows(), w.cols());
        if !(1..=8).contains(&rows)
            || a.bytes() != 2 * u64::from(rows) * u64::from(k)
            || c.bytes() != 4 * u64::from(rows) * u64::from(n)
        {
            return Err("LBF16 readout requires dense T=1..8".into());
        }
        let cols = tile_width(n, k, true)?;
        if block.is_some_and(|width| width != cols) {
            return Err("LBF16 readout block mismatch".into());
        }
        let mut nodes = Vec::new();
        let mut readers: [Vec<usize>; 2] = Default::default();
        // TODO(rusty-bends-overhaul): each full-K product writes one complete [rows,cols] score block before its unpack slot is reused.
        for (i, t) in w.tiles().iter().enumerate() {
            if t.tile_rows() != cols || t.tile_offset() != i as u32 * cols {
                return Err("LBF16 score tile mismatch".into());
            }
            let slot = self.unpack_slot(i, t.decompressed_bytes());
            let b = sub(self.banks.banks()[slot], 0, t.decompressed_bytes())?;
            let op = super::inline::load(launcher, t, self.banks.banks()[slot])?;
            let load = nodes.len();
            nodes.push(Node {
                op: Operation::Tpc(op),
                after: std::mem::take(&mut readers[slot]),
            });
            // The standalone head returns dense row-major scores. In that layout
            // each partial row is a separate contiguous output for the DAG checker.
            let batch = if block.is_some() { rows } else { 1 };
            for row in (0..rows).step_by(batch as usize) {
                let x = sub(
                    a,
                    2 * u64::from(row) * u64::from(k),
                    2 * u64::from(batch) * u64::from(k),
                )?;
                let bytes = 4 * u64::from(batch) * u64::from(cols);
                let y = sub(c, 4 * u64::from(row) * u64::from(n) + i as u64 * bytes, bytes)?;
                let g = Fp32Gemm::new(
                    batch,
                    k,
                    cols,
                    BLayout::Nk,
                    Bf16Matrix::new(x.address(), x.bytes(), k),
                    Bf16Matrix::new(b.address(), b.bytes(), k),
                    Fp32Matrix::new(y.address(), y.bytes(), cols),
                )
                .map_err(|e| format!("LBF16 FP32 readout: {e:?}"))?;
                readers[slot].push(nodes.len());
                nodes.push(Node {
                    op: Operation::Fp32(g),
                    after: vec![load],
                });
            }
        }
        Ok(nodes)
    }

    // TODO(rusty-bends-overhaul): only bank zero may receive a larger tile. Every rewrite waits on that slot's readers.
    fn unpack_slot(&self, index: usize, bytes: u64) -> usize {
        if bytes > self.banks.bank_bytes() { 0 } else { index % 2 }
    }

    fn bf16(
        &self,
        launcher: &dyn PinnedLauncher,
        w: &Lbf16UploadedMatrix,
        a: Span,
        c: Span,
        m: u32,
    ) -> Result<Vec<Node>, String> {
        let (n, k) = (w.rows(), w.cols());
        if !(1..=1024).contains(&m)
            || a.bytes() != 2 * u64::from(m) * u64::from(k)
            || c.bytes() != 2 * u64::from(m) * u64::from(n)
        {
            return Err("invalid LBF16 NK panel".into());
        }
        let mut nodes = vec![];
        let mut readers: [Vec<usize>; 2] = Default::default();
        let mut tiles = w.tiles().iter().collect::<Vec<_>>();
        tiles.sort_by_key(|t| t.tile_rows());
        let join = m > 1 && tiles.len() > 1;
        // TODO(rusty-bends-overhaul): unpack once per 1024-row panel, protect every reader and write disjoint 256-row chunks.
        for (i, t) in tiles.into_iter().enumerate() {
            let slot = self.unpack_slot(i, t.decompressed_bytes());
            let b = sub(self.banks.banks()[slot], 0, t.decompressed_bytes())?;
            let pin = unpack(lbf16_index_space(t.lbf16_rows()).map_err(|e| e.to_string())?);
            let op = launcher.launch_pinned(&pin, &t.tensors(b).map_err(|e| e.to_string())?, t.scalars())?;
            let load = nodes.len();
            nodes.push(Node {
                op: Operation::Tpc(op),
                after: std::mem::take(&mut readers[slot]),
            });
            for row in (0..m).step_by(256) {
                let rows = (m - row).min(256);
                let x = sub(a, 2 * u64::from(row) * u64::from(k), 2 * u64::from(rows) * u64::from(k))?;
                let offset = u64::from(row) * u64::from(n) + u64::from(rows) * u64::from(t.tile_offset());
                let y = sub(
                    if join { self.join } else { c },
                    2 * offset,
                    2 * u64::from(rows) * u64::from(t.tile_rows()),
                )?;
                let g = build_nk_gemm(rows, k, t.tile_rows(), x, b, y).map_err(|e| e.to_string())?;
                readers[slot].push(nodes.len());
                nodes.push(Node {
                    op: Operation::Gemm(g),
                    after: vec![load],
                });
            }
        }
        if join {
            for row in (0..m).step_by(256) {
                let rows = (m - row).min(256);
                let pin = Pinned {
                    file: LBF16_TILE_JOIN_KERNEL_FILE,
                    spec: LBF16_TILE_JOIN_SPEC,
                    scalars: &[],
                    space: lbf16_tile_join_index_space(rows, n).map_err(|e| e.to_string())?,
                };
                let chunk = |s| sub(s, 2 * u64::from(row) * u64::from(n), 2 * u64::from(rows) * u64::from(n));
                let views = [
                    Tensor::dense(chunk(self.join)?, &[128, rows * (n / 128)]).map_err(|e| e.to_string())?,
                    Tensor::dense(chunk(c)?, &[n, rows]).map_err(|e| e.to_string())?,
                ];
                let op = launcher.launch_pinned(&pin, &views, &[w.tiles()[0].tile_rows()])?;
                nodes.push(Node {
                    op: Operation::Tpc(op),
                    after: readers.iter().flatten().copied().collect(),
                });
            }
        }
        Ok(nodes)
    }

    // The ordinary planner checks the full BF16 logical shape. These views may overlap
    // other weights. They exist only until lower() replaces each product, never for submission.
    pub(in crate::engine::nemochonk::cards) fn logical(&self, base: Span, s: Span) -> Result<Span, String> {
        let w = self.matrix(s)?;
        sub(
            base,
            s.address()
                .checked_sub(base.address())
                .ok_or("packed weight below arena")?,
            2 * u64::from(w.rows()) * u64::from(w.cols()),
        )
    }
    pub(in crate::engine::nemochonk::cards) fn logical_mtp(
        &self,
        base: Span,
        w: &mut MtpWeightSpans,
    ) -> Result<(), String> {
        w.linear = self.logical(base, w.linear)?;
        for l in &mut w.layers {
            let a = &mut l.attn;
            let i = a.indexer.as_mut().ok_or("MTP indexer")?;
            let m = &mut l.moe;
            for s in [
                &mut a.wq,
                &mut a.wk,
                &mut a.wv,
                &mut a.wo,
                &mut i.wq_b,
                &mut i.wk,
                &mut m.down_proj_w,
                &mut m.up_proj_w,
                &mut m.shared_w1,
                &mut m.shared_w2,
            ] {
                *s = self.logical(base, *s)?;
            }
        }
        Ok(())
    }

    // TODO(rusty-bends-overhaul): every logical product is fully replaced before submission. Earlier programs finish before any removed dependency.
    pub(in crate::engine::nemochonk::cards) fn lower_panels(
        &self,
        launcher: &dyn PinnedLauncher,
        base: Span,
        group: JoinedNodeGroup,
    ) -> Result<Vec<JoinedNodeGroup>, String> {
        let mut out = Vec::new();
        let mut pending = Vec::new();
        let mut start = 0;
        let flush = |out: &mut Vec<_>, nodes: &mut Vec<Node>| {
            if !nodes.is_empty() {
                out.push(JoinedNodeGroup {
                    nodes: std::mem::take(nodes),
                    reuse: group.reuse.clone(),
                    block_count: group.block_count,
                });
            }
        };
        let mut input = group.nodes.into_iter().enumerate().peekable();
        while let Some((idx, mut node)) = input.next() {
            if let Operation::Gemm(g) = &node.op {
                let [(a, ab), (b, bb), (c, cb)] = g.matrix_spans();
                if let Some(w) = self.matrices.get(&b) {
                    let [m, k, n] = g.dimensions();
                    if g.input() != Input::Bf16
                        || g.b_layout() != BLayout::Nk
                        || g.row_strides() != [k, k, n]
                        || (k, n) != (w.cols(), w.rows())
                        || bb != u64::from(k) * u64::from(n) * 2
                        || node.after.iter().any(|&dep| dep >= idx)
                    {
                        return Err("invalid logical MTP product".into());
                    }
                    flush(&mut out, &mut pending);
                    let view = |addr: u64, len| {
                        sub(
                            base,
                            addr.checked_sub(base.address()).ok_or("MTP view below arena")?,
                            len,
                        )
                    };
                    let (x, y) = (view(a, ab)?, view(c, cb)?);
                    // TODO(rusty-bends-overhaul): only independent, adjacent decode projections with disjoint destinations can share a bank schedule.
                    if m == 1 && w.tiles()[0].decompressed_bytes() <= self.banks.bank_bytes() {
                        let mut products = vec![Lbf16Projection {
                            m,
                            a: x,
                            matrix: w,
                            output: Lbf16Output::Contiguous(y),
                            after_a: &[],
                        }];
                        let mut spans = vec![(x, y)];
                        while products.len() < 4 {
                            let Some((_, next)) = input.peek() else { break };
                            let Operation::Gemm(g) = &next.op else { break };
                            let [(a, ab), (b, bb), (c, cb)] = g.matrix_spans();
                            let Some(right) = self.matrices.get(&b) else { break };
                            let [r, k, n] = g.dimensions();
                            if r != 1
                                || right.tiles()[0].decompressed_bytes() > self.banks.bank_bytes()
                                || g.input() != Input::Bf16
                                || g.b_layout() != BLayout::Nk
                                || g.row_strides() != [k, k, n]
                                || (k, n) != (right.cols(), right.rows())
                                || bb != 2 * u64::from(k) * u64::from(n)
                                || next.after.iter().any(|&dep| dep >= idx)
                            {
                                break;
                            }
                            let (a, c) = (view(a, ab)?, view(c, cb)?);
                            if spans
                                .iter()
                                .any(|&(x, y)| y.overlaps(a) || y.overlaps(c) || x.overlaps(c))
                            {
                                break;
                            }
                            spans.push((a, c));
                            products.push(Lbf16Projection {
                                m,
                                a,
                                matrix: right,
                                output: Lbf16Output::Contiguous(c),
                                after_a: &[],
                            });
                            input.next();
                        }
                        let bind = |t: &[Tensor], sc: &[u32], space| launcher.launch_pinned(&unpack(space), t, sc);
                        let mut nodes = vec![];
                        let binder = Lbf16Binder::Pinned(&bind);
                        let mut tracker = Lbf16BankTracker::new();
                        macro_rules! emit {
                            ($($item:expr),+) => {
                                append_streamed_group(&mut nodes,&binder,&self.banks,&mut tracker,&[$($item),+]).map_err(|e|e.to_string())?
                            };
                        }
                        match products.as_slice() {
                            [a] => {
                                emit!(*a);
                            }
                            [a, b] => {
                                emit!(*a, *b);
                            }
                            [a, b, c] => {
                                emit!(*a, *b, *c);
                            }
                            [a, b, c, d] => {
                                emit!(*a, *b, *c, *d);
                            }
                            _ => return Err("invalid packed group size".into()),
                        }
                        start = idx + products.len();
                        out.push(JoinedNodeGroup {
                            nodes,
                            reuse: self.banks.reuse_spans().to_vec(),
                            block_count: 0,
                        });
                        continue;
                    }
                    for (row, rows) in crate::engine::direct_dense::row_blocks(m) {
                        let rows_of =
                            |s, d: u32| sub(s, 2 * u64::from(row) * u64::from(d), 2 * u64::from(rows) * u64::from(d));
                        let nodes = self.bf16(launcher, w, rows_of(x, k)?, rows_of(y, n)?, rows)?;
                        out.push(JoinedNodeGroup {
                            nodes,
                            reuse: self.banks.reuse_spans().to_vec(),
                            block_count: 0,
                        });
                    }
                    start = idx + 1;
                    continue;
                }
            }
            node.after.retain_mut(|dep| {
                if *dep >= start {
                    *dep -= start;
                    true
                } else {
                    false
                }
            });
            pending.push(node);
        }
        flush(&mut out, &mut pending);
        Ok(out)
    }
}

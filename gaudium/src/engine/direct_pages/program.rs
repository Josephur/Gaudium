//! Program nodes of paged prompt attention with the keys as rows.
//!
//! One *unit* attends the rows of one query block to one block of keys:
//!
//! 1. scores `S^T = K Q^T`, one row per key and one lane per query row (matrix engine);
//! 2. weights in place, `2^(s / 512)` or 0 where the row may not see the key, and each query
//!    row's sum of weights, one partial sum per core (vector cores);
//! 3. `V^T P^T`, a partial value product with one row per channel (matrix engine).
//!
//! The sums come from the vector cores so that a head of 128 channels is exactly one
//! 128-row block of the matrix engines: a 129th row of ones costs a second block (measured
//! 14.0 against 10.4 microseconds for 4096 keys by 1024 rows).
//!
//! The reference of the exponential is fixed, so the partial products of different key
//! blocks add without a rescale. The caller scales the queries so that a score is in units
//! of 1/512 octave, and must bound it below 2^15 units.
use super::kernels::{box_edge, exp_box, space, sum_rows, ExpArgs, PageKernel, PageKernels, CORES};
use super::Error;
use g2cf_exec::{
    arena::Span,
    packets::dag::{Node, Operation},
    runtime::dag::DagBinder,
};
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix, Gemm};

fn bf(s: Span, stride: u32) -> Bf16Matrix {
    Bf16Matrix::new(s.address(), s.bytes(), stride)
}

/// Bytes of `rows x cols` elements of `width` bytes.
pub(crate) const fn matrix_bytes(rows: u32, cols: u32, width: u64) -> u64 {
    rows as u64 * cols as u64 * width
}

/// Rows of a unit's partial over `keys` keys: the channels, then the rows of weight sums.
pub(crate) const fn partial_rows(dim: u32, keys: u32) -> u32 {
    dim + sum_rows(keys)
}

/// The queries of every unit of a pipeline and the tile's positions.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Geometry {
    /// Query rows of a unit (lanes of a score row, e.g. 512 for `Gemm::bf16_nk` or 1024 for prefill).
    pub(crate) rows: u32,
    /// Leading query rows weighed, multiplied by `V^T`, folded and finished (`<= rows`, multiple of 128).
    /// Setting `live_rows < rows` (e.g. 128 for T=1 or 256 for T=16) skips dead padded rows after `K Q^T`.
    pub(crate) live_rows: u32,
    /// Channels of a head.
    pub(crate) dim: u32,
    /// `int32`, word 0 = the tile's first row position.
    pub(crate) cursor: (Span, u32),
    /// `int32`, word 0 = the position of the program's key 0 (keys in position order).
    pub(crate) origin: (Span, u32),
}

/// One unit's operands.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Unit {
    /// `[keys x dim]` bf16.
    pub(crate) keys: Span,
    /// Keys of this unit.
    pub(crate) key_rows: u32,
    /// `[rows x dim]` bf16, scaled so that a score is in units of 1/512 octave.
    pub(crate) queries: Span,
    /// `[dim x keys]` bf16: the values transposed.
    pub(crate) values_t: Span,
    /// `[partial_rows x rows]` f32: the partial value product, then the sums of weights of
    /// each box of the weights' launch (the even query rows of each 128 first, then the odd).
    pub(crate) partial: Span,
    /// What the rows may see.
    pub(crate) mask: ExpArgs,
}

/// Score slots shared by the units of one program, and who read each last.
///
/// Each engine class starts its work in the order of issue, so a unit's value product is
/// issued after the next unit's scores: the matrix engines fill one slot while the vector
/// cores weigh the other, instead of waiting for them.
pub(crate) struct Pipeline<'a, 'k> {
    kernels: &'a PageKernels<'k>,
    geometry: Geometry,
    slots: Vec<Span>,
    last_reader: Vec<Option<usize>>,
    next: usize,
    /// The value product of the unit before, the node of its weights and its slot.
    held: Option<(Operation, usize, usize)>,
}

impl<'a, 'k> Pipeline<'a, 'k> {
    /// `slots` (two or more, disjoint) hold the scores of one unit each, taken in turn.
    // TODO(proof #1217): with two or more slots, a unit's scores are never
    // overwritten before its own value product was issued.
    pub(crate) fn new(kernels: &'a PageKernels<'k>, geometry: Geometry, slots: &[Span]) -> Result<Self, Error> {
        let apart = slots.iter().enumerate().all(|(i, s)| slots[..i].iter().all(|o| !o.overlaps(*s)));
        if slots.len() < 2
            || !apart
            || geometry.rows == 0
            || geometry.live_rows == 0
            || geometry.live_rows > geometry.rows
            || !geometry.live_rows.is_multiple_of(128)
            || geometry.dim == 0
        {
            return Err("paged attention needs two separate score slots and a valid query block".into());
        }
        Ok(Self { kernels, geometry, slots: slots.to_vec(), last_reader: vec![None; slots.len()], next: 0, held: None })
    }

    /// Update the staged chunk origin between chunks within one multi-chunk pipeline.
    #[allow(dead_code)]
    pub(crate) fn set_origin(&mut self, origin: (Span, u32)) {
        self.geometry.origin = origin;
    }

    /// Issue the value product that waits for the next unit's scores, if any.
    fn release(&mut self, nodes: &mut Vec<Node>) -> Option<usize> {
        let (pv, exp_id, slot) = self.held.take()?;
        let id = nodes.len();
        self.last_reader[slot] = Some(id);
        nodes.push(Node { op: pv, after: vec![exp_id] });
        Some(id)
    }

    /// Issue any pending value product without consuming the pipeline (e.g. at a chunk boundary).
    #[allow(dead_code)]
    pub(crate) fn flush(&mut self, nodes: &mut Vec<Node>) -> Option<usize> {
        self.release(nodes)
    }

    /// The last unit's value product. Call once after the last [`Self::unit`].
    pub(crate) fn finish(mut self, nodes: &mut Vec<Node>) {
        self.release(nodes);
    }

    /// Append one unit: its scores, the value product of the unit before, its weights.
    pub(crate) fn unit(&mut self, b: &DagBinder<'_>, nodes: &mut Vec<Node>, u: &Unit) -> Result<(), Error> {
        let g = self.geometry;
        let slot = self.next;
        self.next = (self.next + 1) % self.slots.len();
        // TODO(proof #1217): a unit's views are exactly its operands' extents and its
        // scores lie inside one slot.
        let score_bytes = matrix_bytes(u.key_rows, g.rows, 2);
        let scores = self.slots[slot]
            .subspan(0, score_bytes)
            .map_err(|_| format!("a score slot holds fewer than {} x {} scores", u.key_rows, g.rows))?;
        let keys = u.keys.subspan(0, matrix_bytes(u.key_rows, g.dim, 2))?;
        let queries = u.queries.subspan(0, matrix_bytes(g.rows, g.dim, 2))?;
        let values_t = u.values_t.subspan(0, matrix_bytes(g.dim, u.key_rows, 2))?;
        let live = g.live_rows;
        let product = u.partial.subspan(0, matrix_bytes(g.dim, live, 4))?;
        let sum_rows = sum_rows(u.key_rows);
        let sums = u.partial.subspan(product.bytes(), matrix_bytes(sum_rows, live, 4))?;

        // S^T = K Q^T. The slot's last reader has to be done before it is filled again.
        let qk = Gemm::bf16_nk(u.key_rows, g.dim, g.rows, bf(keys, g.dim), bf(queries, g.dim), bf(scores, g.rows))
            .map_err(|e| format!("scores {} x {}: {e}", u.key_rows, g.rows))?;
        let qk = qk.with_row_loop().or_else(|| qk.with_row_block(512)).unwrap_or(qk);
        let qk_id = nodes.len();
        nodes.push(Node { op: Operation::Gemm(qk), after: self.last_reader[slot].into_iter().collect() });
        self.release(nodes);

        let (exp, weights) = if live == g.rows {
            let exp = self.kernels.launch(
                b,
                PageKernel::Exp,
                &[
                    (g.cursor.0, &[g.cursor.1]),
                    (g.origin.0, &[g.origin.1]),
                    (scores, &[g.rows, u.key_rows]),
                    (sums, &[live, sum_rows]),
                ],
                &u.mask.words(exp_box(u.key_rows)),
                space([u.key_rows, 1], [exp_box(u.key_rows), 1]),
            )?;
            (exp, scores)
        } else {
            let weight_bytes = matrix_bytes(u.key_rows, live, 2);
            let weights = self.slots[slot]
                .subspan(score_bytes, weight_bytes)
                .map_err(|_| format!("a score slot holds fewer than {} x ({} + {}) bf16 elements", u.key_rows, g.rows, live))?;
            let exp = self.kernels.launch(
                b,
                PageKernel::ExpOut,
                &[
                    (g.cursor.0, &[g.cursor.1]),
                    (g.origin.0, &[g.origin.1]),
                    (scores, &[g.rows, u.key_rows]),
                    (weights, &[live, u.key_rows]),
                    (sums, &[live, sum_rows]),
                ],
                &u.mask.words(exp_box(u.key_rows)),
                space([u.key_rows, 1], [exp_box(u.key_rows), 1]),
            )?;
            (exp, weights)
        };
        let exp_id = nodes.len();
        nodes.push(Node { op: Operation::Tpc(exp), after: vec![qk_id] });

        // V^T P^T with the channels as the rows, reading dense `[u.key_rows x live]` weights.
        let pv = crate::engine::direct_dense::preserve_qualified_short_rows(
            Fp32Gemm::new(
                g.dim,
                u.key_rows,
                live,
                BLayout::Kn,
                bf(values_t, u.key_rows),
                bf(weights, live),
                Fp32Matrix::new(product.address(), product.bytes(), live),
            )
            .map_err(|e| format!("value product {} x {} x {}: {e}", g.dim, u.key_rows, live))?,
        );
        let pv = pv.with_tall_rows().unwrap_or(pv);
        self.held = Some((Operation::Fp32(pv), exp_id, slot));
        Ok(())
    }
}

/// The keys of `heads` heads copied into the row order of an interleaved value cache,
/// together with the 64 origin words.
pub(crate) fn stage_keys(
    b: &DagBinder<'_>,
    kernels: &PageKernels<'_>,
    dims: [u32; 3],
    keys: Span,
    origin: Span,
    staged: Span,
    staged_origin: Span,
) -> Result<Operation, Error> {
    let [dim, rows, heads] = dims;
    if !rows.is_multiple_of(128) {
        return Err("staged keys come in 128-key blocks".into());
    }
    let blocks = rows / 128;
    Ok(Operation::Tpc(kernels.launch(
        b,
        PageKernel::Stage,
        &[(keys, &[dim, rows, heads]), (origin, &[64]), (staged, &[dim, rows, heads]), (staged_origin, &[64])],
        &[],
        space([blocks, heads], [box_edge(blocks, CORES / heads.clamp(1, CORES)), 1]),
    )?))
}

/// `V^T` of `keys` value rows: the product of a `dim x dim` identity with the values, which
/// moves every value unchanged. `values_t` is the `[dim x keys]` operand of a unit.
pub(crate) fn transpose_values(dim: u32, keys: u32, identity: Span, values: Span, values_t: Span) -> Result<Operation, Error> {
    let out = values_t.subspan(0, matrix_bytes(dim, keys, 2))?;
    let g = Gemm::bf16_nk(
        dim,
        dim,
        keys,
        bf(identity.subspan(0, matrix_bytes(dim, dim, 2))?, dim),
        bf(values.subspan(0, matrix_bytes(keys, dim, 2))?, dim),
        bf(out, keys),
    )
    .map_err(|e| format!("value transpose {dim} x {keys}: {e}"))?;
    Ok(Operation::Gemm(g))
}

/// The bf16 identity of [`transpose_values`], row-major.
#[allow(dead_code)]
pub(crate) fn identity_bf16(dim: u32) -> Vec<u8> {
    let n = dim as usize;
    let mut v = vec![0u8; n * n * 2];
    for i in 0..n {
        v[(i * n + i) * 2..][..2].copy_from_slice(&0x3f80u16.to_le_bytes());
    }
    v
}

/// Sums of partial products: `partials` holds `pages` sets of `[batch][channels][rows]` f32
/// (`channels` = [`partial_rows`]), `sums` one. With `first` the sums are only written.
pub(crate) fn fold(
    b: &DagBinder<'_>,
    kernels: &PageKernels<'_>,
    dims: [u32; 3],
    pages: u32,
    partials: Span,
    sums: Span,
    first: bool,
) -> Result<Operation, Error> {
    let [rows, channels, batch] = dims;
    let per_core = (CORES / batch.clamp(1, CORES)).max(1);
    let (bc, bb) = if batch >= CORES { (channels, box_edge(batch, CORES)) } else { (box_edge(channels, per_core), 1) };
    Ok(Operation::Tpc(kernels.launch(
        b,
        PageKernel::Fold,
        &[(partials, &[rows, channels, batch, pages]), (sums, &[rows, channels, batch])],
        &[u32::from(first)],
        space([channels, batch], [bc, bb]),
    )?))
}

/// The normalised output `[batch][rows][dim]` f32 (even channels of a 128-channel block in
/// lanes 0..63, odd ones in lanes 64..127) from the sums `[batch][channels][rows]`, whose
/// rows past `dim` are the rows of weight sums.
pub(crate) fn finish(
    b: &DagBinder<'_>,
    kernels: &PageKernels<'_>,
    dims: [u32; 3],
    dim: u32,
    sums: Span,
    out: Span,
) -> Result<Operation, Error> {
    let [rows, channels, batch] = dims;
    if channels <= dim || !rows.is_multiple_of(128) {
        return Err("the sums hold whole 128-row blocks and at least one row of weights".into());
    }
    let blocks = rows / 64;
    let bx = if batch >= CORES { [blocks, box_edge(batch, CORES)] } else { [box_edge(blocks, CORES / batch.max(1)), 1] };
    Ok(Operation::Tpc(kernels.launch(
        b,
        PageKernel::Finish,
        &[(sums, &[rows, channels, batch]), (out, &[dim, rows, batch])],
        &[],
        space([blocks, batch], bx),
    )?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_is_bf16_ones_on_the_diagonal() {
        let id = identity_bf16(128);
        assert_eq!(id.len(), 128 * 128 * 2);
        let at = |r: usize, c: usize| u16::from_le_bytes([id[(r * 128 + c) * 2], id[(r * 128 + c) * 2 + 1]]);
        assert_eq!((at(0, 0), at(5, 5), at(127, 127), at(5, 6), at(6, 5)), (0x3f80, 0x3f80, 0x3f80, 0, 0));
    }

    #[test]
    fn a_partial_has_one_sum_row_per_core_box() {
        assert_eq!(partial_rows(128, 4096), 152);
        assert_eq!(partial_rows(128, 2560), 151);
        assert_eq!(partial_rows(128, 128), 144);
    }
}

//! The sparse attention of a step: its products and their memory.
//!
//! QSA uses the gathered K and V planes in their original physical order.
//! Each product reduces all of K into FP32 before any subsequent TPC work.
use super::{Bf16Matrix, Bindings, NodeIoView, Result, Shape, Span};
use crate::engine::direct_dense::f32_tiles;
use g2cf_mme_desc::{BLayout, Fp32Batch, Fp32Gemm, Fp32Matrix};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Attention {
    pub shape: Shape,
    pub operands: [String; 3],
    pub(in super::super) dims: [Vec<u64>; 3],
}

// One FP32 indexer product has four rows per input and one column
// per four context positions. The standard packed BF16 descriptor spans
// 64 rows by 4096 columns. See the SDK's tile_shape and Partition::fits_work.
// TODO(proof #1217): the product and one outgoing signal must
// fit strictly below the 128-increment completion depth in a single window.
pub(in super::super) fn indexer_fits(rows: u64, ctx: u64) -> bool {
    let m = rows.div_ceil(16);
    let n = ctx.div_ceil(16_384);
    m.checked_mul(n)
        .and_then(|work| work.checked_add(1))
        .is_some_and(|total| total < 128)
}

impl Attention {
    pub(super) fn from_graph(node: &NodeIoView<'_>, shape: &Shape) -> Result<Option<Self>> {
        Self::from_graph_rows(node, shape, 1)
    }

    /// The same three products when a step packs `rows` target rows.
    pub(super) fn from_graph_rows(
        node: &NodeIoView<'_>,
        shape: &Shape,
        rows: u64,
    ) -> Result<Option<Self>> {
        Self::from_graph_rows_mode(node, shape, rows, false)
    }

    /// The same three products for an opt-in wide prompt-only step (`rows` in `{128, 256}`).
    pub(super) fn from_graph_wide_prompt(
        node: &NodeIoView<'_>,
        shape: &Shape,
        rows: u64,
    ) -> Result<Option<Self>> {
        Self::from_graph_rows_mode(node, shape, rows, true)
    }

    fn from_graph_rows_mode(
        node: &NodeIoView<'_>,
        shape: &Shape,
        rows: u64,
        allow_wide_prompt: bool,
    ) -> Result<Option<Self>> {
        let [a, b, c] = [&node.inputs[0], &node.inputs[1], &node.outputs[0]];
        if width(shape, allow_wide_prompt) != Some(rows)
            || shape.operands != "bf16"
            || a.persistent
            || c.persistent
            || b.persistent != (shape.batch == 1)
            || (b.persistent && !b.name.ends_with("_ibcache"))
        {
            return Ok(None);
        }
        let op = Self {
            shape: shape.clone(),
            operands: [a, b, c].map(|t| t.name.to_owned()),
            dims: [a, b, c].map(|t| t.dims.to_vec()),
        };
        if [a, b, c].map(|t| t.bytes) != op.plain_sizes() {
            return Err(format!("inconsistent FP32 matrix extents at {}", node.name));
        }
        Ok(Some(op))
    }

    /// The extents of the graph's tensors.
    fn plain_sizes(&self) -> [u64; 3] {
        let Shape { batch, m, k, n, .. } = self.shape;
        [batch * m * k * 2, batch * k * n * 2, batch * m * n * 4]
    }

    /// Whether these are the value products of a wide prompt tile, which take both heads of a row at once.
    pub(in super::super) fn beside(&self) -> bool {
        !self.shape.transpose_b && super::super::wide_prompt::is_wide_rows(self.shape.batch / 2)
    }

    /// The extents of what the products read and write. Both heads side by side
    /// ([`beside`](super::super::replay::beside)) make every query head's row of sums twice as wide.
    pub(in super::super) fn sizes(&self) -> [u64; 3] {
        let [a, b, c] = self.plain_sizes();
        [a, b, if self.beside() { 2 * c } else { c }]
    }

    // TODO(proof #1217): Batch planes partition three disjoint tensors without a transpose copy or reduction split.
    // Wide prompt indexer products (m > 256) split along M in 64-row chunks so each FP32 op stays <= 64 tiles through 1M context.
    pub(in super::super) fn bind(&self, buffers: [Span; 3]) -> Result<Vec<Fp32Gemm>> {
        self.bind_front(buffers, u64::MAX, false)
    }

    /// The products of [`Self::bind`] with the index product cut to its first `columns` blocks. Its
    /// scores lie packed at the start of their tensor: the SDK lets no reader see a tensor whose
    /// writers left holes. Without `planes` they are rows of `columns` scores. With them each
    /// activation of [`INDEX_COLUMNS`] blocks has a dense plane of its own, all rows of it, and every
    /// product is one tile ([`f32_tiles`]).
    // TODO(proof #1217): the cut product reads the queries and the first `columns` keys of
    // the whole one, its row chunks write one dense run of the score tensor, and either layout has
    // the same tiles.
    pub(in super::super) fn bind_front(&self, buffers: [Span; 3], columns: u64, planes: bool) -> Result<Vec<Fp32Gemm>> {
        let [a, b, c] = buffers;
        let allow_wide = self.shape.m > 256 || self.shape.batch > 128;
        if width(&self.shape, allow_wide).is_none()
            || buffers.map(|s| s.bytes()) != self.sizes()
            || a.overlaps(b)
            || a.overlaps(c)
            || b.overlaps(c)
        {
            return Err("invalid QSA matrix binding".into());
        }
        let s = &self.shape;
        let (m, k, n) = (s.m as u32, s.k as u32, s.n as u32);
        let (layout, ldb) = if s.transpose_b {
            (BLayout::Nk, k)
        } else {
            (BLayout::Kn, n)
        };
        let mut products = Vec::new();
        if self.beside() {
            // The values of both heads side by side: the weights of all 16 query
            // heads against 512 columns, of which each reads the 256 of its own.
            // TODO(proof #1217): one product a row, over that row's weights and values alone.
            for i in 0..s.batch / 2 {
                let plane = |x: Span| {
                    let bytes = x.bytes() / (s.batch / 2);
                    x.subspan(i * bytes, bytes).map_err(|e| e.to_string())
                };
                let (a, b, c) = (plane(a)?, plane(b)?, plane(c)?);
                let g = Fp32Gemm::new(2 * m, k, 2 * n, layout, Bf16Matrix::new(a.address(), a.bytes(), k), Bf16Matrix::new(b.address(), b.bytes(), 2 * n), Fp32Matrix::new(c.address(), c.bytes(), 2 * n));
                products.push(g.map_err(|e| e.to_string())?);
            }
        } else if s.batch == 1 && planes {
            let live = n.min(u32::try_from(columns).unwrap_or(u32::MAX));
            products = f32_tiles(m, k, live, layout, [INDEX_ROWS, INDEX_COLUMNS], buffers).map_err(|e| e.to_string())?;
        } else if s.batch == 1 && m > 256 && m.is_multiple_of(64) {
            let chunks = u64::from(m / 64);
            let live = n.min(u32::try_from(columns).unwrap_or(u32::MAX));
            let a_chunk = a.bytes() / chunks;
            let c_chunk = 64 * u64::from(live) * 4;
            for i in 0..chunks {
                let a_i = a.subspan(i * a_chunk, a_chunk).map_err(|e| e.to_string())?;
                let b_i = b.subspan(0, u64::from(live) * s.k * 2).map_err(|e| e.to_string())?;
                let c_i = c.subspan(i * c_chunk, c_chunk).map_err(|e| e.to_string())?;
                products.push(
                    Fp32Gemm::new(
                        64,
                        k,
                        live,
                        layout,
                        Bf16Matrix::new(a_i.address(), a_i.bytes(), k),
                        Bf16Matrix::new(b_i.address(), b_i.bytes(), ldb),
                        Fp32Matrix::new(c_i.address(), c_i.bytes(), live),
                    )
                    .map_err(|e| e.to_string())?,
                );
            }
        } else {
            // (the gathered planes of a batch are read whole)
            let live = if s.batch == 1 { n.min(u32::try_from(columns).unwrap_or(u32::MAX)) } else { n };
            for i in 0..s.batch {
                let plane = |x: Span| {
                    let bytes = x.bytes() / s.batch;
                    x.subspan(i * bytes, bytes).map_err(|e| e.to_string())
                };
                let (a, mut b, mut c) = (plane(a)?, plane(b)?, plane(c)?);
                if live < n {
                    b = b.subspan(0, u64::from(live) * s.k * 2).map_err(|e| e.to_string())?;
                    c = c.subspan(0, u64::from(live) * s.m * 4).map_err(|e| e.to_string())?;
                }
                products.push(
                    crate::engine::direct_dense::preserve_qualified_short_rows(
                        Fp32Gemm::new(
                            m,
                            k,
                            live,
                            layout,
                            Bf16Matrix::new(a.address(), a.bytes(), k),
                            Bf16Matrix::new(b.address(), b.bytes(), ldb),
                            Fp32Matrix::new(c.address(), c.bytes(), live),
                        )
                        .map_err(|e| e.to_string())?,
                    ),
                );
            }
        }
        Fp32Batch::new(&products).map_err(|e| e.to_string())?;
        Ok(products)
    }
}

/// Blocks one tile of the index product scores: all the columns a product may have and still be one
/// tile.
pub(in super::super) const INDEX_COLUMNS: u32 = 4096;
/// Query-head rows of one such tile. A launch costs the engines about a microsecond on top of its
/// arithmetic, which 64 rows by [`INDEX_COLUMNS`] do not outweigh.
pub(in super::super) const INDEX_ROWS: u32 = 512;

// TODO(proof #1217): Packed rows widen the indexer product in M and add
// one plane per row and KV head to the gathered products. Each plane keeps the
// one-row M, K and N.
fn width(s: &Shape, allow_wide_prompt: bool) -> Option<u64> {
    if s.output != "f32" {
        return None;
    }
    let rows = match (s.m, s.k, s.n, s.transpose_b) {
        (m, 128, n, true) if s.batch == 1 && m.is_multiple_of(4) && n >= 1024 && n.is_multiple_of(1024) && n <= 262_144 => m / 4,
        (8, 256, 2176, true) | (8, 2176, 256, false) if s.batch.is_multiple_of(2) => s.batch / 2,
        _ => return None,
    };
    (super::WIDTHS.contains(&rows)
        || (allow_wide_prompt && super::super::wide_prompt::is_wide_rows(rows)))
    .then_some(rows)
}

impl Bindings<'_> {
    /// Bind the full indexer cache or two independent gathered KV heads.
    pub fn attention(&self, name: &str) -> Result<Vec<Fp32Gemm>> {
        let op = self
            .plan
            .attention
            .get(name)
            .ok_or("unknown attention product")?;
        let [a, b, c] = &op.operands;
        op.bind([
            self.tensor(a, false)?,
            self.tensor(b, false)?,
            self.tensor(c, false)?,
        ])
    }
}
